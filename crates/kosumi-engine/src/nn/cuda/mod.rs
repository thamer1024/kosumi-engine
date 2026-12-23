//! The literal port of KataGo 1.19.0's CUDA backend (`cpp/neuralnet/cudabackend.cpp`,
//! `cudaandrocmbackend.inc`, `cudaandrocmhelpers.inc` and `cudaflashmma.cuh`, the
//! `KATAGO_GPU_CUDA` path).
//!
//! KataGo's kernels are used as they are, compiled ahead of time to PTX
//! (`tools/build_cuda_ptx.py`); the host code that launches them is ported to Rust. Differences
//! from KataGo are in DIFFERENCES.md: the configuration KataGo builds without cudnn_frontend
//! and CUTLASS (`NO_CUDNN_SDPA`, `NO_CUTLASS_FUSED_FFN`); `cublasHgemm` read from cuBLAS by
//! name.
//!
//! Each batch size's run of the net is recorded as a CUDA graph and replayed ([`graph`]), as
//! KataGo does in FP16 since 1.19.0. Each `cudnnConvolutionForward` costs about 58 µs of the CPU, so for
//! small batches launching the layers one by one takes longer than the GPU's work.

mod blas;
mod graph;
pub(crate) mod helpers;
pub(crate) mod kernels;
mod layers;
mod transformer;

use std::cell::Cell;
use std::sync::{Arc, RwLockWriteGuard};

use cudarc::driver::{CudaContext, CudaStream, PinnedHostSlice, result as drv, sys};

use self::graph::ForwardGraphs;
pub(crate) use self::helpers::MmaAccumulation;
use self::layers::{
    CudaHandles, CudnnManager, DevBuf, Layout, Masks, PolicyHead, ScratchBuffers, Trunk, ValueHead,
    Workspace, check_buffer_size,
};
use super::backend::err;
use super::backend::{
    self, BackendError, BatchPolicy, ContextParams, HandleParams, LoadedModel, LogSink,
    ModelHeader, NetInput, NetOutput, WarmupConfig, WarmupPasses,
};
use super::desc::{Block, ModelDesc, ModelError};
use super::inputs::MAX_BOARD_LEN;
use super::tensor_limits;

type Result<T> = std::result::Result<T, BackendError>;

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
    /// `cudaMmaAttentionFP16Accum`.
    pub(crate) mma_accumulation: MmaAccumulation,
    /// `cudaUseCudaGraphs`.
    pub(crate) use_cuda_graphs: Option<bool>,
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
            mma_accumulation: MmaAccumulation::Fp16,
            use_cuda_graphs: None,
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
    // synchronized at the end of `run_batch`.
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
    /// Dropped before the buffers they use.
    graphs: ForwardGraphs,
    /// KataGo `CudaHandles::isWarmup`.
    is_warmup: bool,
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
    /// Dropped after all that was made on it.
    context: Arc<Cuda>,
    /// Taken when the handle is dropped, and dropped last, so that no other handle on the GPU
    /// records a graph while the parts above are released.
    capture_exclusion: Option<RwLockWriteGuard<'static, ()>>,
}

impl Drop for ComputeHandle {
    fn drop(&mut self) {
        self.capture_exclusion = Some(graph::exclude_captures(self.context.gpu()));
        // Wait for work that may still use the buffers, as KataGo's destructor.
        let _ = self.handles.stream.synchronize();
    }
}

/// Until it is disarmed, takes the lock against recordings when dropped, for what is dropped after
/// it. KataGo `ComputeHandle::ComputeHandle` `ReleaseOnFailure`.
struct ExcludeCapturesOnFailure<'a> {
    gpu: usize,
    held: &'a Cell<Option<RwLockWriteGuard<'static, ()>>>,
    armed: bool,
}

impl Drop for ExcludeCapturesOnFailure<'_> {
    fn drop(&mut self) {
        if self.armed {
            self.held.set(Some(graph::exclude_captures(self.gpu)));
        }
    }
}

impl ComputeHandle {
    /// KataGo `NeuralNet::createComputeHandle` and `ComputeHandle::ComputeHandle`.
    fn new(cuda: Arc<Cuda>, max_batch_size: usize) -> Result<Self> {
        let st = &cuda.settings;
        let desc = &cuda.desc;
        check_max_batch_size_for_kernels(&cuda, max_batch_size)?;
        // After an error, the parts already made are dropped in the reverse order of these
        // declarations: first `on_failure`, which takes the lock, then they, then the lock.
        let captures_held = Cell::new(None);
        let (mut h, model, scratch, buffers);
        let mut on_failure = ExcludeCapturesOnFailure {
            gpu: cuda.gpu(),
            held: &captures_held,
            armed: true,
        };
        h = CudaHandles::new(&cuda.ctx)?;
        let (fp16, nhwc) = cuda.fp16_nhwc;
        h.use_1x1_matmul_mode = st.use_1x1_matmul;
        h.fuse_residual_norm = st.fuse_residual_norm;
        h.combine_qkv = st.combine_qkv;
        h.mma_accumulation = st.mma_accumulation;
        // Every GPU the kernels load on has compute capability 7.5, so the probe decides.
        let want_mma = st.use_mma_attention.unwrap_or(true);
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
        model = Model::new(&h, desc, max, lens, true, layout)?;
        scratch = ScratchBuffers::new(&h.stream, max, cuda.nn_x_len, cuda.nn_y_len, fp16);
        buffers = Buffers::new(&h, &model, &scratch)?;
        let xy = (cuda.nn_x_len * cuda.nn_y_len) as usize;
        let input_buffers = InputBuffers::new(&cuda.ctx, desc, max_batch_size, xy);
        // Synchronize after creating buffers and copying all the weights, just in case.
        h.stream.synchronize().map_err(err)?;
        let graphs = cuda.forward_graphs(max_batch_size);
        on_failure.armed = false;
        drop(on_failure);
        Ok(Self {
            graphs,
            is_warmup: false,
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
            context: cuda,
            capture_exclusion: None,
        })
    }

    /// KataGo `NeuralNet::getOutput`, from the inputs' copy into the host buffers to the
    /// reading of the outputs. The inputs arrive NHWC with their symmetry applied, and the
    /// outputs leave NHWC.
    fn run_batch(&mut self, input: &NetInput<'_>) -> Result<NetOutput> {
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
        let meta_bufs = b.input_meta.as_ref().zip(b.input_meta_float.as_ref());
        let (input_to, global_to) = if self.using_fp16 {
            (&b.input_float, &b.input_global_float)
        } else {
            (&b.input, &b.input_global)
        };
        htod(s, input_to.ptr, &ib.user_input.slice()?[..n * ns])?;
        htod(s, global_to.ptr, &ib.user_input_global.slice()?[..n * ng])?;
        if let Some((mh, mf)) = meta_bufs {
            let meta_to = if self.using_fp16 { mf } else { mh };
            htod(s, meta_to.ptr, &ib.user_input_meta.slice()?[..n * nm])?;
        }

        // What runs on the device, the same for every batch of `n`.
        let forward = || -> Result<()> {
            if self.using_fp16 {
                let to_half = |from: &DevBuf, to: &DevBuf, elts: usize| {
                    helpers::copy_to_half(k, s, from.ptr, to.ptr, (elts * n) as i32)
                };
                to_half(&b.input_float, &b.input, ns)?;
                to_half(&b.input_global_float, &b.input_global, ng)?;
                if let Some((mh, mf)) = meta_bufs {
                    to_half(mf, mh, nm)?;
                }
            }
            m.apply(h, &self.scratch, n as i32, self.require_exact_nn_len, b)
        };
        self.graphs
            .run(&h.stream, &self.scratch, n, self.is_warmup, forward)?;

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
            nchw_to_nhwc(policy_src, np, xy)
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

/// The rows of `src`, each of `channels` planes of `xy` positions, with the channels last.
fn nchw_to_nhwc(src: &[f32], channels: usize, xy: usize) -> Vec<f32> {
    let mut out = vec![0.0; src.len()];
    let row = channels * xy;
    for (to, from) in out.chunks_exact_mut(row).zip(src.chunks_exact(row)) {
        for c in 0..channels {
            for i in 0..xy {
                to[i * channels + c] = from[c * xy + i];
            }
        }
    }
    out
}

/// A model to run on KataGo's CUDA backend.
pub(crate) struct CudaModel {
    desc: Arc<ModelDesc>,
    settings: CudaSettings,
}

impl CudaModel {
    /// `desc` with scale 8 applied to it, as KataGo's `LoadedModel` does.
    ///
    /// # Errors
    ///
    /// Scale 8 cannot be applied to the model.
    pub(crate) fn new(
        mut desc: ModelDesc,
        settings: CudaSettings,
    ) -> std::result::Result<Self, ModelError> {
        desc.apply_scale8_to_reduce_activations()?;
        Ok(Self {
            desc: Arc::new(desc),
            settings,
        })
    }
}

impl LoadedModel for CudaModel {
    fn desc(&self) -> &ModelDesc {
        &self.desc
    }

    fn create_context(
        &self,
        params: &ContextParams,
    ) -> std::result::Result<Arc<dyn backend::ComputeContext>, ModelError> {
        Ok(Arc::new(Cuda::new(self, params)?))
    }
}

/// KataGo `ComputeContext` (CUDA): the device's context, and what each server thread's handle
/// is made from.
struct Cuda {
    ctx: Arc<CudaContext>,
    desc: Arc<ModelDesc>,
    header: ModelHeader,
    settings: CudaSettings,
    nn_x_len: i32,
    nn_y_len: i32,
    fp16_nhwc: (bool, bool),
    device_name: String,
    /// The major and minor compute capability.
    compute_capability: (i32, i32),
    log: LogSink,
}

/// KataGo 1.19.0 `checkMaxBatchSizeForKernels`: refuses, before anything is built, a batch size
/// whose tensors the kernels cannot index. The attention bias has the positions squared for each
/// batch element.
fn check_max_batch_size_for_kernels(cuda: &Cuda, max_batch_size: usize) -> Result<()> {
    let positions = i64::from(cuda.nn_x_len) * i64::from(cuda.nn_y_len);
    let mut channels = i64::from(tensor_limits::max_channels_per_position(
        &cuda.desc,
        tensor_limits::Projections::Separate,
    ));
    if Block::contain_transformer_recursive(&cuda.desc.trunk.blocks) {
        channels = channels.max(positions);
    }
    tensor_limits::check_max_batch_size_fits(
        "CUDA",
        &format!("its widest activation tensor, with {channels} values per board position,"),
        max_batch_size,
        positions * channels,
        tensor_limits::MAX_ELEMENTS_INT32_INDEXED,
    )
}

impl Cuda {
    /// The device's number, KataGo's `gpuIdxForThisThread` with -1 as 0.
    fn gpu(&self) -> usize {
        usize::try_from(self.settings.gpu_idx).unwrap_or(0)
    }

    /// The graphs of a new handle, as `cudaUseCudaGraphs` asks. KataGo uses them in FP16 only;
    /// here FP32 nets have them too, which makes small batches much faster (DIFFERENCES.md).
    fn forward_graphs(&self, max_batch_size: usize) -> ForwardGraphs {
        let log = Arc::clone(&self.log);
        let by_default = graph::on_by_default(self.compute_capability);
        if self.settings.use_cuda_graphs.unwrap_or(by_default) {
            log(&format!(
                "Cuda backend: using CUDA graphs for forward passes at batch sizes up to {}",
                graph::MAX_CAPTURED_BATCH_SIZE
            ));
            return ForwardGraphs::new(max_batch_size, self.gpu(), log);
        }
        if self.settings.use_cuda_graphs.is_none() {
            log(
                "Cuda backend: not using CUDA graphs, off by default on RTX 30xx or other compute capability 8.6 GPUs due to rare crashes when running concurrently with other GPU use (set cudaUseCudaGraphs = true to enable them)",
            );
        }
        ForwardGraphs::disabled(log)
    }

    /// Starts CUDA on the configured device for `model`.
    ///
    /// # Errors
    ///
    /// The CUDA libraries or the device could not be started, or the settings ask for what
    /// the device cannot do.
    fn new(model: &CudaModel, params: &ContextParams) -> std::result::Result<Self, ModelError> {
        let CudaModel { desc, settings } = model;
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
        let fp16_nhwc = fp16_and_nhwc(settings, desc, major, minor)?;
        let device_name = ctx.name().map_err(|e| ModelError(e.to_string()))?;
        Ok(Self {
            ctx,
            desc: Arc::clone(desc),
            header: desc.as_ref().into(),
            settings: settings.clone(),
            nn_x_len: params.nn_x_len as i32,
            nn_y_len: params.nn_y_len as i32,
            fp16_nhwc,
            device_name,
            compute_capability: (major, minor),
            log: Arc::clone(&params.log),
        })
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

impl backend::ComputeContext for Cuda {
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

    fn model_header(&self) -> &ModelHeader {
        &self.header
    }

    fn create_handle(
        self: Arc<Self>,
        params: &HandleParams,
    ) -> Result<Box<dyn backend::ComputeHandle>> {
        Ok(Box::new(ComputeHandle::new(self, params.max_batch_size)?))
    }
}

impl backend::ComputeHandle for ComputeHandle {
    fn is_using_fp16(&self) -> bool {
        self.using_fp16
    }

    /// KataGo 1.19.0 `getWarmupConfig` without cuDNN's attention. A warmup run is the first run of
    /// its batch size, and an ordinary one after it records the graph, so that no timed run does.
    fn warmup_config(&self) -> WarmupConfig {
        let graphs = self.graphs.max_batch_size();
        let passes = |warmup_mode, ordinary| WarmupPasses {
            warmup_mode_max_batch_size: warmup_mode,
            ordinary_max_batch_size: ordinary,
        };
        WarmupConfig {
            normal: passes(1, 0),
            for_timing: passes(graphs.max(1), graphs),
        }
    }

    fn set_is_warmup(&mut self, is_warmup: bool) -> bool {
        std::mem::replace(&mut self.is_warmup, is_warmup)
    }

    fn get_output(&mut self, input: &NetInput<'_>) -> Result<NetOutput> {
        if input.x_len != self.nn_x_len as usize || input.y_len != self.nn_y_len as usize {
            return Err(BackendError(format!(
                "CUDA backend: the net runs at {}x{}, not {}x{}",
                self.nn_x_len, self.nn_y_len, input.x_len, input.y_len
            )));
        }
        self.run_batch(input)
    }
}

#[cfg(test)]
mod tests {
    use super::backend::ComputeHandle as _;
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
        let c = desc.num_input_channels as usize;
        let g = desc.num_input_global_channels as usize;
        let settings = CudaSettings {
            // Also where they are off by default.
            use_cuda_graphs: Some(true),
            ..CudaSettings::new(Some(true))
        };
        let model = CudaModel::new(desc, settings).unwrap();
        let cuda = Arc::new(Cuda::new(&model, &ContextParams::unlogged(19)).unwrap());
        let mut handle = ComputeHandle::new(cuda, 4).unwrap();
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
            let runs: Vec<NetOutput> = (0..3).map(|_| handle.run_batch(&input).unwrap()).collect();
            for run in &runs[1..] {
                assert_eq!(run.policy, runs[0].policy, "batch {batch}");
                assert_eq!(run.value, runs[0].value, "batch {batch}");
                assert_eq!(run.ownership, runs[0].ownership, "batch {batch}");
            }
            assert!(
                handle.graphs.is_recorded(batch),
                "batch {batch} was not recorded"
            );
        }
        let positions = 2;
        let input = NetInput {
            batch: positions,
            x_len: 19,
            y_len: 19,
            spatial: &vec![1.0f32; positions * 361 * c],
            global: &vec![0.0f32; positions * g],
            meta: None,
        };
        assert!(!handle.set_is_warmup(true));
        for _ in 0..3 {
            handle.run_batch(&input).unwrap();
        }
        assert!(!handle.graphs.is_recorded(positions), "a warmup run");
        assert!(handle.set_is_warmup(false));
        handle.run_batch(&input).unwrap();
        assert!(handle.graphs.is_recorded(positions), "the first run after");
    }
}
