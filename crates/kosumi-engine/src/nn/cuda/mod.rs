//! The literal port of KataGo 1.18.1's CUDA backend (`cpp/neuralnet/cudabackend.cpp`,
//! `cudaandrocmbackend.inc`, `cudaandrocmhelpers.inc` and `cudaflashmma.cuh`, the
//! `KATAGO_GPU_CUDA` path).
//!
//! KataGo's kernels are used as they are, compiled ahead of time to PTX
//! (`tools/build_cuda_ptx.py`); the host code that launches them is ported to Rust. Differences
//! from KataGo are in DIFFERENCES.md: the configuration KataGo builds without cudnn_frontend
//! and CUTLASS (`NO_CUDNN_SDPA`, `NO_CUTLASS_FUSED_FFN`); `cublasHgemm` read from cuBLAS by
//! name; the compute handles kept in a pool, one for each server thread that runs at once.
//!
//! # Where this differs from KataGo on purpose: CUDA graphs
//!
//! KataGo launches every kernel, cuDNN call and cuBLAS call of the net at every evaluation.
//! Each `cudnnConvolutionForward` costs about 58 µs of the CPU, so for b10c128 in a batch of
//! 2, 1.4 ms of a 1.8 ms evaluation is the CPU launching cuDNN while the GPU waits (measured
//! 2026-12-10 on an RTX 4070 Ti). An app searching with 4 threads has batches this
//! small. Here each batch size's run of the net ([`Model::apply`]) is recorded once as a CUDA
//! graph and replayed ([`ComputeHandle::run_net`]): the same layers, kernels and cuDNN and
//! cuBLAS calls with the same arguments, launched at once. The outputs are the same to the bit
//! (`recorded_runs_match_the_direct_run`). On Windows, b10c128 with 4 search threads went from
//! 1086 visits/s (as KataGo's CUDA, 1103) to 5035, and tf3 from about 730 to 876.
//!
//! This replaced an earlier CUDA backend of this engine (its own kernels, CUDA graphs, im2col
//! in place of cuDNN), which was faster than KataGo's for the same reason but did not follow
//! KataGo's code; with graphs this port was faster than it at every thread count
//! (DIFFERENCES.md, 2026-12-10). `KOSUMI_CUDA_NO_GRAPH=1` launches as KataGo does, to
//! compare with it.

mod blas;
pub(crate) mod helpers;
pub(crate) mod kernels;
mod layers;
mod transformer;

use std::sync::{Arc, Mutex, PoisonError};

use cudarc::driver::{CudaContext, CudaStream, PinnedHostSlice, result as drv, sys};

use self::layers::{
    CudaHandles, CudnnManager, DevBuf, Layout, Masks, PolicyHead, ScratchBuffers, Trunk, ValueHead,
    Workspace, check_buffer_size,
};
use super::backend::err;
use super::backend::{Backend, BackendError, BatchPolicy, NetInput, NetOutput};
use super::desc::{Block, ModelDesc, ModelError};
use super::inputs::MAX_BOARD_LEN;

type Result<T> = std::result::Result<T, BackendError>;

/// Whether `KOSUMI_CUDA_NO_GRAPH=1` asks to launch every kernel as KataGo does, without
/// recording CUDA graphs (DIFFERENCES.md), to compare with KataGo.
fn graphs_disabled() -> bool {
    std::env::var("KOSUMI_CUDA_NO_GRAPH").is_ok_and(|v| v == "1")
}

/// How one batch size's run of the net is launched. Not in KataGo, which launches each
/// kernel, cuDNN and cuBLAS call every time; cuDNN's calls alone take about 60 µs of the CPU
/// each, more than the GPU's work on small batches (DIFFERENCES.md).
enum NetRun {
    /// Not run yet: run directly, which also allocates the scratch buffers the net needs.
    Unrun,
    /// Run once: record a graph at the next run.
    RanOnce,
    /// Replay the recorded graph.
    Graph(Graph),
    /// Recording failed, or graphs are disabled: run directly.
    Direct,
}

/// A recorded run of the net.
struct Graph(cudarc::driver::CudaGraph);

// SAFETY: a graph is launched and dropped only by the compute handle that holds it, which one
// thread at a time uses, binding the context to that thread first.
unsafe impl Send for Graph {}

/// The settings of KataGo's CUDA backend that the engine reads from the config. `None` is
/// KataGo's `enabled_t::Auto`.
#[derive(Debug, Clone)]
pub(crate) struct CudaSettings {
    /// `useFP16`.
    pub(crate) fp16: Option<bool>,
    /// `cudaUseNHWC`.
    pub(crate) nhwc: Option<bool>,
    /// `cudaUse1x1Matmul`.
    pub(crate) use_1x1_matmul: Option<bool>,
    /// `cudaUseMmaAttention`.
    pub(crate) use_mma_attention: Option<bool>,
    /// `cudaFuseResidualNorm`.
    pub(crate) fuse_residual_norm: bool,
    /// `cudaCombineQKV`.
    pub(crate) combine_qkv: bool,
    /// `requireMaxBoardSize`: no masking, the board fills the net.
    pub(crate) require_exact_nn_len: bool,
    /// `cudaDeviceToUse`, -1 for KataGo's "whatever CUDA believes GPU 0 to be".
    pub(crate) gpu_idx: i32,
}

impl CudaSettings {
    /// KataGo's defaults (`createComputeContext`), with `useFP16` as given.
    pub(crate) fn new(fp16: Option<bool>) -> Self {
        Self {
            fp16,
            nhwc: None,
            use_1x1_matmul: None,
            use_mma_attention: None,
            fuse_residual_norm: true,
            combine_qkv: true,
            require_exact_nn_len: false,
            gpu_idx: -1,
        }
    }
}

/// KataGo `Model` (CUDA).
struct Model {
    model_version: i32,
    max_batch_size: i32,
    xy: i32,
    num_input_channels: i32,
    num_input_global_channels: i32,
    num_input_meta_channels: i32,
    num_policy_channels: i32,
    num_value_channels: i32,
    num_score_value_channels: i32,
    num_ownership_channels: i32,
    layout: Layout,
    inputs_using_nhwc: bool,
    trunk: Trunk,
    policy_head: PolicyHead,
    value_head: ValueHead,
    // Last, as KataGo's: the layers hold its descriptors.
    _manager: CudnnManager,
}

impl Model {
    /// KataGo `Model::Model`. The input sizes were checked when the model was loaded.
    fn new(
        h: &CudaHandles,
        desc: &ModelDesc,
        max_batch_size: i32,
        (nn_x_len, nn_y_len): (i32, i32),
        inputs_use_nhwc: bool,
        layout: Layout,
    ) -> Result<Self> {
        if nn_x_len > MAX_BOARD_LEN as i32 || nn_y_len > MAX_BOARD_LEN as i32 {
            return Err(err(format!(
                "nnXLen ({nn_x_len}) or nnYLen ({nn_y_len}) is greater than NNPos::MAX_BOARD_LEN ({MAX_BOARD_LEN})"
            )));
        }
        for c in [
            desc.num_input_channels,
            desc.num_input_global_channels,
            desc.num_input_meta_channels,
            desc.num_policy_channels,
            desc.num_value_channels,
            desc.num_score_value_channels,
            desc.num_ownership_channels,
        ] {
            check_buffer_size(max_batch_size, nn_x_len, nn_y_len, c)?;
        }
        let manager = CudnnManager::new(max_batch_size, nn_x_len, nn_y_len);
        let trunk = Trunk::new(h, &manager, &desc.trunk, inputs_use_nhwc, layout)?;
        let policy_head = PolicyHead::new(h, &manager, &desc.policy_head, layout)?;
        let value_head = ValueHead::new(h, &manager, &desc.value_head, layout)?;
        Ok(Self {
            model_version: desc.model_version,
            max_batch_size,
            xy: nn_x_len * nn_y_len,
            num_input_channels: desc.num_input_channels,
            num_input_global_channels: desc.num_input_global_channels,
            num_input_meta_channels: desc.num_input_meta_channels,
            num_policy_channels: desc.num_policy_channels,
            num_value_channels: desc.num_value_channels,
            num_score_value_channels: desc.num_score_value_channels,
            num_ownership_channels: desc.num_ownership_channels,
            layout,
            inputs_using_nhwc: inputs_use_nhwc,
            trunk,
            policy_head,
            value_head,
            _manager: manager,
        })
    }

    /// KataGo `Model::requiredWorkspaceBytes`.
    fn required_workspace_bytes(&self, h: &CudaHandles, batch_size: i32) -> Result<usize> {
        Ok(self
            .trunk
            .required_workspace_bytes(h, batch_size)?
            .max(self.policy_head.required_workspace_bytes(h, batch_size)?)
            .max(self.value_head.required_workspace_bytes(h, batch_size)?))
    }

    /// KataGo `Model::apply`.
    fn apply(
        &self,
        h: &CudaHandles,
        scratch: &ScratchBuffers,
        batch_size: i32,
        require_exact_nn_len: bool,
        b: &Buffers,
    ) -> Result<()> {
        let mask = scratch.take(scratch.get_buf_size_xy(1))?;
        let mask_float = scratch.take(scratch.get_buf_size_xy_float(1))?;
        let mask_sum = scratch.take(scratch.get_buf_size_float(1))?;
        let (k, s, half) = (&h.kernels, &*h.stream, self.layout.fp16);
        let (n, c, xy) = (batch_size, self.num_input_channels, self.xy);
        if self.inputs_using_nhwc {
            helpers::channel0_extract_nhwc(k, s, half, b.input.ptr, mask.buf(), n, xy, c)?;
        } else {
            helpers::channel0_extract_nchw(k, s, half, b.input.ptr, mask.buf(), n, c, xy)?;
        }
        // KataGo `fillMaskFloatBufAndMaskSumBuf`.
        let mask_float_buf = if half {
            helpers::copy_from_half(k, s, mask.buf(), mask_float.buf(), n * xy)?;
            mask_float.buf()
        } else {
            mask.buf()
        };
        helpers::pool_rows_sum_nchw(k, s, mask_float_buf, mask_sum.buf(), n, 1, xy, 1.0)?;
        // Don't do any masking if we know the board is exactly the desired size. The global
        // pooling needs the mask's sum no matter what.
        let masks = if require_exact_nn_len {
            Masks {
                mask: 0,
                mask_float: 0,
                mask_sum: mask_sum.buf(),
            }
        } else {
            Masks {
                mask: mask.buf(),
                mask_float: mask_float_buf,
                mask_sum: mask_sum.buf(),
            }
        };

        let trunk = scratch.take(scratch.get_buf_size_xy(self.trunk.trunk_num_channels))?;
        let ws = Workspace {
            buf: b.workspace.ptr,
            bytes: b.workspace_bytes,
        };
        let meta = b.input_meta.as_ref().map_or(0, |m| m.ptr);
        self.trunk.apply(
            h,
            scratch,
            n,
            b.input.ptr,
            b.input_global.ptr,
            meta,
            masks,
            trunk.buf(),
            ws,
        )?;
        self.policy_head.apply(
            h,
            scratch,
            n,
            masks,
            trunk.buf(),
            b.policy_pass.ptr,
            b.policy.ptr,
            ws,
        )?;
        self.value_head.apply(
            h,
            scratch,
            n,
            masks,
            trunk.buf(),
            b.value.ptr,
            b.score_value.ptr,
            b.ownership.ptr,
            ws,
        )
    }
}

/// KataGo `Buffers` (CUDA): the device's inputs, outputs and workspace.
struct Buffers {
    input_float: DevBuf,
    input: DevBuf,
    input_global_float: DevBuf,
    input_global: DevBuf,
    input_meta_float: Option<DevBuf>,
    input_meta: Option<DevBuf>,
    policy_pass: DevBuf,
    policy: DevBuf,
    value: DevBuf,
    score_value: DevBuf,
    ownership: DevBuf,
    workspace: DevBuf,
    workspace_bytes: usize,
}

impl Buffers {
    /// KataGo `Buffers::Buffers`.
    fn new(h: &CudaHandles, m: &Model, scratch: &ScratchBuffers) -> Result<Self> {
        let st = &h.stream;
        let xyf = scratch.batch_xy_float_bytes;
        let f = scratch.batch_float_bytes;
        let xyb = scratch.batch_xy_bytes;
        let b = scratch.batch_bytes;
        let ch = |c: i32| c as usize;
        let p2 = m.policy_head.p2_channels;
        let ok = match m.model_version {
            v if v >= 17 => p2 == 2 || p2 == 4,
            16 => p2 == 4,
            v if v >= 12 => p2 == 2,
            _ => p2 == 1,
        };
        assert!(ok, "unexpected policy channels {p2}");
        let (meta_float, meta) = if m.num_input_meta_channels > 0 {
            (
                Some(DevBuf::malloc(st, ch(m.num_input_meta_channels) * f)?),
                Some(DevBuf::malloc(st, ch(m.num_input_meta_channels) * b)?),
            )
        } else {
            (None, None)
        };
        // The requiredWorkspaceBytes calls could give values non-monotone in batch size, such
        // as if the convolution algorithm changes, so all batch sizes are asked.
        let mut bytes = 0;
        for batch_size in 1..=m.max_batch_size {
            bytes = bytes.max(m.required_workspace_bytes(h, batch_size)?);
        }
        Ok(Self {
            input_float: DevBuf::malloc(st, ch(m.num_input_channels) * xyf)?,
            input: DevBuf::malloc(st, ch(m.num_input_channels) * xyb)?,
            input_global_float: DevBuf::malloc(st, ch(m.num_input_global_channels) * f)?,
            input_global: DevBuf::malloc(st, ch(m.num_input_global_channels) * b)?,
            input_meta_float: meta_float,
            input_meta: meta,
            policy_pass: DevBuf::malloc(st, ch(p2) * f)?,
            policy: DevBuf::malloc(st, ch(p2) * xyf)?,
            value: DevBuf::malloc(st, ch(m.value_head.value_channels) * f)?,
            score_value: DevBuf::malloc(st, ch(m.value_head.score_value_channels) * f)?,
            // Both an fp16 intermediate and the final fp32 output, so fp32-sized.
            ownership: DevBuf::malloc(st, ch(m.value_head.ownership_channels) * xyf)?,
            workspace: DevBuf::malloc(st, bytes)?,
            workspace_bytes: bytes,
        })
    }
}

/// A host buffer of KataGo's `InputBuffers`: pinned, or pageable when pinned memory runs out
/// (`InputBuffers::mallocPinned`).
enum HostBuf {
    Pinned(PinnedHostSlice<f32>),
    Pageable(Vec<f32>),
}

// SAFETY: the pinned memory is plain host memory, used by one thread at a time.
unsafe impl Send for HostBuf {}

impl HostBuf {
    /// KataGo `InputBuffers::mallocPinned`.
    fn new(ctx: &Arc<CudaContext>, len: usize) -> Self {
        let len = len.max(1);
        // SAFETY: as KataGo's, the buffer is written before it is read.
        match unsafe { ctx.alloc_pinned_with_flags::<f32>(len, sys::CU_MEMHOSTALLOC_PORTABLE) } {
            Ok(p) => Self::Pinned(p),
            Err(_) => Self::Pageable(vec![0.0; len]),
        }
    }

    fn slice(&mut self) -> Result<&mut [f32]> {
        match self {
            Self::Pinned(p) => p.as_mut_slice().map_err(err),
            Self::Pageable(v) => Ok(v),
        }
    }
}

/// KataGo `InputBuffers` (CUDA): the host's inputs and outputs.
struct InputBuffers {
    user_input: HostBuf,
    user_input_global: HostBuf,
    user_input_meta: HostBuf,
    policy_pass_results: HostBuf,
    policy_results: HostBuf,
    value_results: HostBuf,
    score_value_results: HostBuf,
    ownership_results: HostBuf,
}

impl InputBuffers {
    /// KataGo `InputBuffers::InputBuffers`.
    fn new(ctx: &Arc<CudaContext>, m: &ModelDesc, max_batch: usize, xy: usize) -> Self {
        let n = |c: i32| c as usize * max_batch;
        Self {
            user_input: HostBuf::new(ctx, n(m.num_input_channels) * xy),
            user_input_global: HostBuf::new(ctx, n(m.num_input_global_channels)),
            user_input_meta: HostBuf::new(ctx, n(m.num_input_meta_channels)),
            policy_pass_results: HostBuf::new(ctx, n(m.num_policy_channels)),
            policy_results: HostBuf::new(ctx, n(m.num_policy_channels) * xy),
            value_results: HostBuf::new(ctx, n(m.num_value_channels)),
            score_value_results: HostBuf::new(ctx, n(m.num_score_value_channels)),
            ownership_results: HostBuf::new(ctx, n(m.num_ownership_channels) * xy),
        }
    }
}

/// `cudaMemcpyAsync` from the host to the device on `stream`.
fn htod(stream: &CudaStream, dst: DevPtr, src: &[f32]) -> Result<()> {
    if src.is_empty() {
        return Ok(());
    }
    // SAFETY: `dst` holds `src`'s length (KataGo's sizes); `src` lives until the stream is
    // synchronized at the end of `get_output`.
    unsafe { drv::memcpy_htod_async(dst, src, stream.cu_stream()) }.map_err(err)
}

/// `cudaMemcpyAsync` from the device to the host on `stream`.
fn dtoh(stream: &CudaStream, dst: &mut [f32], src: DevPtr) -> Result<()> {
    if dst.is_empty() {
        return Ok(());
    }
    // SAFETY: as `htod`.
    unsafe { drv::memcpy_dtoh_async(dst, src, stream.cu_stream()) }.map_err(err)
}

use self::helpers::DevPtr;

/// KataGo `ComputeHandle` (CUDA), with its `InputBuffers`.
struct ComputeHandle {
    /// How each batch size, from 1, runs the net. Dropped before the buffers they use.
    net_runs: Vec<NetRun>,
    max_batch_size: usize,
    // Dropped in this order: the buffers, then the layers, then the handles they use.
    input_buffers: InputBuffers,
    buffers: Buffers,
    scratch: ScratchBuffers,
    model: Model,
    handles: CudaHandles,
    using_fp16: bool,
    using_nhwc: bool,
    require_exact_nn_len: bool,
    nn_x_len: i32,
    nn_y_len: i32,
}

impl Drop for ComputeHandle {
    fn drop(&mut self) {
        // Wait for work that may still use the buffers, as KataGo's destructor.
        let _ = self.handles.stream.synchronize();
    }
}

impl ComputeHandle {
    /// KataGo `NeuralNet::createComputeHandle` and `ComputeHandle::ComputeHandle`.
    fn new(cuda: &Cuda, max_batch_size: usize) -> Result<Self> {
        let st = &cuda.settings;
        let desc = &cuda.desc;
        let mut h = CudaHandles::new(&cuda.ctx)?;
        let (fp16, nhwc) = cuda.fp16_nhwc;
        h.use_1x1_matmul_mode = st.use_1x1_matmul;
        h.fuse_residual_norm = st.fuse_residual_norm;
        h.combine_qkv = st.combine_qkv;
        let want_mma = st
            .use_mma_attention
            .unwrap_or(h.major_compute_capability >= 8);
        h.mma_attention_enabled =
            want_mma && helpers::flash_attention_mma_supported(&h.kernels, &h.stream);
        if want_mma && !h.mma_attention_enabled && st.use_mma_attention == Some(true) {
            return Err(err(
                "Cuda backend: cudaUseMmaAttention=true but the mma flash attention kernel is not functional on this GPU/driver/build",
            ));
        }
        let max = max_batch_size as i32;
        let layout = Layout { fp16, nhwc };
        let lens = (cuda.nn_x_len, cuda.nn_y_len);
        // The evaluator gives NHWC inputs, KataGo's CUDA default (`cudaInputsUseNHWC`).
        let model = Model::new(&h, desc, max, lens, true, layout)?;
        let scratch = ScratchBuffers::new(&h.stream, max, cuda.nn_x_len, cuda.nn_y_len, fp16);
        let buffers = Buffers::new(&h, &model, &scratch)?;
        let xy = (cuda.nn_x_len * cuda.nn_y_len) as usize;
        let input_buffers = InputBuffers::new(&cuda.ctx, desc, max_batch_size, xy);
        // Synchronize after creating buffers and copying all the weights, just in case.
        h.stream.synchronize().map_err(err)?;
        let no_graphs = graphs_disabled();
        Ok(Self {
            net_runs: (0..max_batch_size)
                .map(|_| {
                    if no_graphs {
                        NetRun::Direct
                    } else {
                        NetRun::Unrun
                    }
                })
                .collect(),
            max_batch_size,
            input_buffers,
            buffers,
            scratch,
            model,
            handles: h,
            using_fp16: fp16,
            using_nhwc: nhwc,
            require_exact_nn_len: st.require_exact_nn_len,
            nn_x_len: cuda.nn_x_len,
            nn_y_len: cuda.nn_y_len,
        })
    }

    /// Runs the net on a batch of `n` (KataGo `Model::apply`), replaying a recorded graph
    /// from the third run of each batch size: the first allocates the scratch buffers, the
    /// second records the graph (and then launches it). A run that cannot be recorded is run
    /// directly from then on.
    fn run_net(
        state: &mut NetRun,
        m: &Model,
        h: &CudaHandles,
        scratch: &ScratchBuffers,
        n: i32,
        require_exact_nn_len: bool,
        b: &Buffers,
    ) -> Result<()> {
        match state {
            NetRun::Graph(g) => return g.0.launch().map_err(err),
            NetRun::Direct => return m.apply(h, scratch, n, require_exact_nn_len, b),
            NetRun::Unrun => {
                m.apply(h, scratch, n, require_exact_nn_len, b)?;
                *state = NetRun::RanOnce;
                return Ok(());
            }
            NetRun::RanOnce => {}
        }
        // Thread-local: other threads' CUDA calls do not spoil the recording.
        let mode = sys::CUstreamCaptureMode::CU_STREAM_CAPTURE_MODE_THREAD_LOCAL;
        let recorded = h.stream.begin_capture(mode).map_err(err).and_then(|()| {
            scratch.set_recording(true);
            let ran = m.apply(h, scratch, n, require_exact_nn_len, b);
            scratch.set_recording(false);
            let graph = h.stream.end_capture(sys::CUgraphInstantiate_flags(0));
            ran?;
            graph
                .map_err(err)?
                .ok_or_else(|| err("CUDA: an empty graph"))
        });
        match recorded {
            Ok(graph) => {
                graph.launch().map_err(err)?;
                *state = NetRun::Graph(Graph(graph));
                Ok(())
            }
            Err(_) => {
                // Nothing ran while recording.
                *state = NetRun::Direct;
                m.apply(h, scratch, n, require_exact_nn_len, b)
            }
        }
    }

    /// KataGo `NeuralNet::getOutput`, from the inputs' copy into the host buffers to the
    /// reading of the outputs. The inputs arrive NHWC with their symmetry applied, and the
    /// outputs leave NHWC.
    fn get_output(&mut self, input: &NetInput<'_>) -> Result<NetOutput> {
        let n = input.batch;
        assert!(n > 0 && n <= self.max_batch_size);
        self.handles.ctx.bind_to_thread().map_err(err)?;
        let m = &self.model;
        let xy = (self.nn_x_len * self.nn_y_len) as usize;
        let ns = m.num_input_channels as usize * xy;
        let ng = m.num_input_global_channels as usize;
        let nm = m.num_input_meta_channels as usize;
        let ib = &mut self.input_buffers;
        ib.user_input.slice()?[..n * ns].copy_from_slice(&input.spatial[..n * ns]);
        ib.user_input_global.slice()?[..n * ng].copy_from_slice(&input.global[..n * ng]);
        if nm > 0 {
            let meta = input
                .meta
                .ok_or_else(|| err("CUDA backend: the model needs SGF metadata inputs"))?;
            ib.user_input_meta.slice()?[..n * nm].copy_from_slice(&meta[..n * nm]);
        }

        let b = &self.buffers;
        let h = &self.handles;
        let s = &*h.stream;
        let k = &h.kernels;
        let ni = n as i32;
        let meta_bufs = b.input_meta.as_ref().zip(b.input_meta_float.as_ref());
        if self.using_fp16 {
            htod(s, b.input_float.ptr, &ib.user_input.slice()?[..n * ns])?;
            htod(
                s,
                b.input_global_float.ptr,
                &ib.user_input_global.slice()?[..n * ng],
            )?;
            if let Some((_, mf)) = meta_bufs {
                htod(s, mf.ptr, &ib.user_input_meta.slice()?[..n * nm])?;
            }
            let i = |v: usize| v as i32;
            helpers::copy_to_half(k, s, b.input_float.ptr, b.input.ptr, i(ns) * ni)?;
            helpers::copy_to_half(
                k,
                s,
                b.input_global_float.ptr,
                b.input_global.ptr,
                i(ng) * ni,
            )?;
            if let Some((mh, mf)) = meta_bufs {
                helpers::copy_to_half(k, s, mf.ptr, mh.ptr, i(nm) * ni)?;
            }
        } else {
            htod(s, b.input.ptr, &ib.user_input.slice()?[..n * ns])?;
            htod(
                s,
                b.input_global.ptr,
                &ib.user_input_global.slice()?[..n * ng],
            )?;
            if let Some((mh, _)) = meta_bufs {
                htod(s, mh.ptr, &ib.user_input_meta.slice()?[..n * nm])?;
            }
        }

        Self::run_net(
            &mut self.net_runs[n - 1],
            m,
            h,
            &self.scratch,
            ni,
            self.require_exact_nn_len,
            b,
        )?;

        let np = m.num_policy_channels as usize;
        let nv = m.num_value_channels as usize;
        let nsv = m.num_score_value_channels as usize;
        let no = m.num_ownership_channels as usize;
        dtoh(
            s,
            &mut ib.policy_pass_results.slice()?[..n * np],
            b.policy_pass.ptr,
        )?;
        dtoh(
            s,
            &mut ib.policy_results.slice()?[..n * np * xy],
            b.policy.ptr,
        )?;
        dtoh(s, &mut ib.value_results.slice()?[..n * nv], b.value.ptr)?;
        dtoh(
            s,
            &mut ib.score_value_results.slice()?[..n * nsv],
            b.score_value.ptr,
        )?;
        dtoh(
            s,
            &mut ib.ownership_results.slice()?[..n * no * xy],
            b.ownership.ptr,
        )?;
        s.synchronize().map_err(err)?;

        let policy_src = &ib.policy_results.slice()?[..n * np * xy];
        let policy = if self.using_nhwc {
            policy_src.to_vec()
        } else {
            let mut out = vec![0.0; policy_src.len()];
            for (row, src) in out
                .chunks_exact_mut(np * xy)
                .zip(policy_src.chunks_exact(np * xy))
            {
                for c in 0..np {
                    for i in 0..xy {
                        row[i * np + c] = src[c * xy + i];
                    }
                }
            }
            out
        };
        Ok(NetOutput {
            policy,
            policy_pass: ib.policy_pass_results.slice()?[..n * np].to_vec(),
            value: ib.value_results.slice()?[..n * nv].to_vec(),
            score_value: ib.score_value_results.slice()?[..n * nsv].to_vec(),
            ownership: ib.ownership_results.slice()?[..n * no * xy].to_vec(),
        })
    }
}

/// KataGo's CUDA backend: the device's context, and a compute handle for each server thread
/// that runs at once.
pub(crate) struct Cuda {
    // Dropped before the context.
    handles: Mutex<Vec<ComputeHandle>>,
    ctx: Arc<CudaContext>,
    desc: Arc<ModelDesc>,
    settings: CudaSettings,
    nn_x_len: i32,
    nn_y_len: i32,
    fp16_nhwc: (bool, bool),
    device_name: String,
    max_batch_size: Mutex<usize>,
}

impl Cuda {
    /// Starts CUDA on the configured device for `desc`, to which scale 8 has been applied as
    /// KataGo's `LoadedModel` does.
    ///
    /// # Errors
    ///
    /// The CUDA libraries or the device could not be started, or the settings ask for what
    /// the device cannot do.
    pub(crate) fn new(
        desc: &ModelDesc,
        nn_x_len: usize,
        nn_y_len: usize,
        settings: CudaSettings,
    ) -> std::result::Result<Self, ModelError> {
        // A missing library makes cudarc panic when it is first called.
        // SAFETY: each only tries to load its library.
        let present = unsafe {
            [
                (
                    "the CUDA driver",
                    if cfg!(windows) { "nvcuda" } else { "cuda" },
                    sys::is_culib_present(),
                ),
                ("cuBLAS", "cublas", cudarc::cublas::sys::is_culib_present()),
                ("cuDNN", "cudnn", cudarc::cudnn::sys::is_culib_present()),
            ]
        };
        if let Some((name, lib, _)) = present.iter().find(|(_, _, here)| !here) {
            return Err(ModelError(format!(
                "{name}'s library could not be loaded (none of {} is on the library path, PATH on Windows)",
                cudarc::get_lib_name_candidates(lib).join(", ")
            )));
        }
        let ordinal = usize::try_from(settings.gpu_idx.max(0)).unwrap_or(0);
        let ctx = std::panic::catch_unwind(|| CudaContext::new(ordinal))
            .map_err(|_| ModelError("the CUDA driver library could not be loaded".to_owned()))?
            .map_err(|e| ModelError(e.to_string()))?;
        // SAFETY: each compute handle uses its one stream only, so no buffer needs
        // synchronizing between streams.
        unsafe { ctx.disable_event_tracking() };
        let (major, minor) = ctx
            .compute_capability()
            .map_err(|e| ModelError(e.to_string()))?;
        let fp16_nhwc = fp16_and_nhwc(&settings, desc, major, minor)?;
        let device_name = ctx.name().map_err(|e| ModelError(e.to_string()))?;
        Ok(Self {
            handles: Mutex::new(Vec::new()),
            ctx,
            desc: Arc::new(desc.clone()),
            settings,
            nn_x_len: nn_x_len as i32,
            nn_y_len: nn_y_len as i32,
            fp16_nhwc,
            device_name,
            max_batch_size: Mutex::new(1),
        })
    }

    fn take_handle(&self, batch: usize) -> Result<ComputeHandle> {
        let wanted = (*self
            .max_batch_size
            .lock()
            .unwrap_or_else(PoisonError::into_inner))
        .max(batch);
        let mut handles = self.handles.lock().unwrap_or_else(PoisonError::into_inner);
        while let Some(h) = handles.pop() {
            if h.max_batch_size >= batch {
                return Ok(h);
            }
        }
        drop(handles);
        ComputeHandle::new(self, wanted)
    }
}

/// KataGo `createComputeHandle`'s choice of `useFP16` and `useNHWC` for the GPU.
fn fp16_and_nhwc(
    st: &CudaSettings,
    desc: &ModelDesc,
    major: i32,
    minor: i32,
) -> std::result::Result<(bool, bool), ModelError> {
    let (fp16, mut nhwc) = if major < 5 || (major == 5 && minor < 3) {
        // Old GPUs: FP32, and explicitly fail if FP16 is enabled.
        if st.fp16 == Some(true) {
            return Err(ModelError(
                "Cuda device versions below 5.3 do not support useFP16=true".to_owned(),
            ));
        }
        (false, st.nhwc == Some(true))
    } else if major < 7 {
        // These support FP16 if the user wants; Pascal defaults to FP32 too.
        (st.fp16 == Some(true), st.nhwc == Some(true))
    } else {
        // On Volta and higher, FP16 and NHWC together because of the tensor cores.
        let fp16 = st.fp16 != Some(false);
        (fp16, st.nhwc == Some(true) || (st.nhwc.is_none() && fp16))
    };
    // The transformer blocks support NHWC only.
    // KataGo `TrunkDesc::hasAnyTransformerBlocks` (the model files have no arch summary).
    let has_transformer = Block::contain_transformer_recursive(&desc.trunk.blocks);
    if !nhwc && has_transformer {
        if st.nhwc == Some(false) {
            return Err(ModelError(
                "CUDA backend: transformer models require NHWC, but cudaUseNHWC=false was set"
                    .to_owned(),
            ));
        }
        nhwc = true;
    }
    Ok((fp16, nhwc))
}

impl Backend for Cuda {
    fn name(&self) -> &'static str {
        "CUDA"
    }

    fn device(&self) -> String {
        format!(
            "{} (CUDA, useFP16 = {} useNHWC = {})",
            self.device_name, self.fp16_nhwc.0, self.fp16_nhwc.1
        )
    }

    fn batch_policy(&self) -> BatchPolicy {
        BatchPolicy::Dynamic
    }

    fn prepare(&self, max_batch_size: usize) -> Result<()> {
        *self
            .max_batch_size
            .lock()
            .unwrap_or_else(PoisonError::into_inner) = max_batch_size;
        // Made now, as KataGo makes each server thread's handle when the thread starts.
        let handle = self.take_handle(max_batch_size)?;
        self.handles
            .lock()
            .unwrap_or_else(PoisonError::into_inner)
            .push(handle);
        Ok(())
    }

    fn apply(&self, input: &NetInput<'_>) -> Result<NetOutput> {
        if input.x_len != self.nn_x_len as usize || input.y_len != self.nn_y_len as usize {
            return Err(BackendError(format!(
                "CUDA backend: the net runs at {}x{}, not {}x{}",
                self.nn_x_len, self.nn_y_len, input.x_len, input.y_len
            )));
        }
        let mut handle = self.take_handle(input.batch)?;
        let out = handle.get_output(input);
        // A handle whose run failed is dropped rather than reused.
        if out.is_ok() {
            self.handles
                .lock()
                .unwrap_or_else(PoisonError::into_inner)
                .push(handle);
        }
        out
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    /// The first run of a batch size (direct), the second (recorded, then launched) and the
    /// third (replayed) give the same outputs. Run with `--ignored` on an NVIDIA GPU, with
    /// NVRTC, cuBLAS and cuDNN where the system finds them.
    #[test]
    #[ignore = "needs an NVIDIA GPU"]
    fn recorded_runs_match_the_direct_run() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let model = root.join("reference/model/kata1-b10c128-s1141046784-d204142634.txt.gz");
        let desc = ModelDesc::load(&model).unwrap();
        let cuda = Cuda::new(&desc, 19, 19, CudaSettings::new(Some(true))).unwrap();
        cuda.prepare(4).unwrap();
        let c = desc.num_input_channels as usize;
        let g = desc.num_input_global_channels as usize;
        for batch in [1, 3] {
            let mut spatial = vec![0.0f32; batch * 361 * c];
            for (i, v) in spatial.iter_mut().enumerate() {
                // On-board marks in channel 0, a few stones elsewhere.
                *v = if i % c == 0 || i % 7 == 1 { 1.0 } else { 0.0 };
            }
            let global = vec![0.0f32; batch * g];
            let input = NetInput {
                batch,
                x_len: 19,
                y_len: 19,
                spatial: &spatial,
                global: &global,
                meta: None,
            };
            let runs: Vec<NetOutput> = (0..3).map(|_| cuda.apply(&input).unwrap()).collect();
            for run in &runs[1..] {
                assert_eq!(run.policy, runs[0].policy, "batch {batch}");
                assert_eq!(run.value, runs[0].value, "batch {batch}");
                assert_eq!(run.ownership, runs[0].ownership, "batch {batch}");
            }
            let handles = cuda.handles.lock().unwrap();
            assert!(
                matches!(handles[0].net_runs[batch - 1], NetRun::Graph(_)),
                "batch {batch} was not recorded"
            );
        }
    }
}
