//! The layers of KataGo 1.19.0's CUDA backend (`cpp/neuralnet/cudaandrocmbackend.inc`, the
//! `KATAGO_GPU_CUDA` path): `CudaHandles`, `CudnnManager`, `ScratchBuffers`, the layers, the
//! blocks, the trunk and the heads.
//!
//! Device buffers are addresses ([`DevPtr`]) as KataGo's `void*`, owned by [`DevBuf`]s. Layers
//! that KataGo builds per batch size (cuDNN descriptors and algorithms) are vectors indexed by
//! `batch_size - 1`, KataGo's `ByBatchSize`.

use std::cell::{Cell, RefCell};
use std::collections::HashMap;
use std::sync::{Arc, Mutex, PoisonError};

use cudarc::cublas::CudaBlas;
use cudarc::cublas::sys::{cublasOperation_t, cublasSgemm_v2};
use cudarc::cudnn::sys as dnn;
use cudarc::driver::{CudaContext, CudaSlice, CudaStream, DevicePtr};
use half::f16;

use super::blas::{self, HALF_ONE, HALF_ZERO};
use super::helpers::{self as hp, DevPtr, MmaAccumulation, ScaleBiasBufs};
use super::kernels::Kernels;
use super::transformer::{RmsNormLayer, TransformerAttentionBlock, TransformerFfnBlock};
use crate::nn::backend::BackendError;
use crate::nn::backend::err;
use crate::nn::desc::{
    Activation, ActivationLayerDesc, BatchNormLayerDesc, Block, ConvLayerDesc,
    GlobalPoolingResidualBlockDesc, MatBiasLayerDesc, MatMulLayerDesc,
    NestedBottleneckResidualBlockDesc, PolicyHeadDesc, ResidualBlockDesc, SgfMetadataEncoderDesc,
    TrunkDesc, TrunkTip, ValueHeadDesc,
};

type Result<T> = std::result::Result<T, BackendError>;

/// KataGo's `int activation`, `ACTIVATION_*` of `activations.h`.
pub(crate) fn activation_code(a: Activation) -> i32 {
    match a {
        Activation::Identity => hp::ACTIVATION_IDENTITY,
        Activation::Relu => hp::ACTIVATION_RELU,
        Activation::Mish => hp::ACTIVATION_MISH,
        Activation::Silu => hp::ACTIVATION_SILU,
        Activation::MishScale8 => hp::ACTIVATION_MISH_SCALE8,
    }
}

/// An error unless `status` is success, KataGo's `CUDNN_ERR`.
pub(crate) fn dnn_check(status: dnn::cudnnStatus_t, what: &str) -> Result<()> {
    if status == dnn::cudnnStatus_t::CUDNN_STATUS_SUCCESS {
        Ok(())
    } else {
        Err(err(format!("{what}: cuDNN error {status:?}")))
    }
}

/// KataGo `CudaUtils::checkBufferSize`.
pub(crate) fn check_buffer_size(batch: i32, x: i32, y: i32, channels: i32) -> Result<()> {
    if i64::from(batch) * i64::from(x) * i64::from(y) * i64::from(channels) >= 1 << 31 {
        return Err(err(
            "Batch size too large, resulting GPU buffers might exceed 2^31 entries which is not currently supported",
        ));
    }
    Ok(())
}

/// The memory of a [`DevBuf`], of whichever element type it was filled with.
#[expect(
    dead_code,
    reason = "held only to own the memory, read through its address"
)]
enum Owned {
    Bytes(CudaSlice<u8>),
    Floats(CudaSlice<f32>),
    Halfs(CudaSlice<u16>),
}

/// A device buffer, KataGo's `cudaMalloc`ed `void*`. One of 0 bytes is `NULL`.
pub(crate) struct DevBuf {
    _mem: Option<Owned>,
    /// Its address.
    pub(crate) ptr: DevPtr,
}

impl DevBuf {
    /// KataGo's `cudaMalloc`: `bytes` bytes, not cleared.
    pub(crate) fn malloc(stream: &Arc<CudaStream>, bytes: usize) -> Result<Self> {
        if bytes == 0 {
            return Ok(Self { _mem: None, ptr: 0 });
        }
        // SAFETY: as KataGo's, the buffer is written before it is read.
        let mem = unsafe { stream.alloc::<u8>(bytes) }.map_err(err)?;
        let ptr = mem.device_ptr(stream).0;
        Ok(Self {
            _mem: Some(Owned::Bytes(mem)),
            ptr,
        })
    }

    /// KataGo `CudaUtils::mallocAndCopyToDevice`: the weights, as halfs when `fp16` (rounded
    /// once, as `half_float::half_cast`), waiting until they are copied.
    pub(crate) fn from_weights(
        stream: &Arc<CudaStream>,
        weights: &[f32],
        fp16: bool,
    ) -> Result<Self> {
        if weights.is_empty() {
            return Ok(Self { _mem: None, ptr: 0 });
        }
        let (mem, ptr) = if fp16 {
            let halfs: Vec<u16> = weights
                .iter()
                .map(|&w| f16::from_f32(w).to_bits())
                .collect();
            let mem = stream.clone_htod(&halfs).map_err(err)?;
            let ptr = mem.device_ptr(stream).0;
            (Owned::Halfs(mem), ptr)
        } else {
            let mem = stream.clone_htod(weights).map_err(err)?;
            let ptr = mem.device_ptr(stream).0;
            (Owned::Floats(mem), ptr)
        };
        stream.synchronize().map_err(err)?;
        Ok(Self {
            _mem: Some(mem),
            ptr,
        })
    }
}

/// KataGo `CudaHandles`: the stream, the cuBLAS and cuDNN handles, and the settings the layers
/// read when they are built. Also the loaded kernels, which KataGo links in.
pub(crate) struct CudaHandles {
    /// The device's context.
    pub(crate) ctx: Arc<CudaContext>,
    /// All the handle's work runs on this stream.
    pub(crate) stream: Arc<CudaStream>,
    /// cuBLAS, on the stream.
    pub(crate) blas: CudaBlas,
    /// cuDNN, on the stream.
    pub(crate) cudnn: dnn::cudnnHandle_t,
    /// KataGo's kernels.
    pub(crate) kernels: Kernels,
    /// The compute capability.
    pub(crate) major_compute_capability: i32,
    /// `cudaUse1x1Matmul`: `None` for `auto`.
    pub(crate) use_1x1_matmul_mode: Option<bool>,
    /// Whether the tensor-core flash attention runs.
    pub(crate) mma_attention_enabled: bool,
    /// `cudaMmaAttentionFP16Accum`.
    pub(crate) mma_accumulation: MmaAccumulation,
    /// `cudaFuseResidualNorm`.
    pub(crate) fuse_residual_norm: bool,
    /// `cudaCombineQKV`.
    pub(crate) combine_qkv: bool,
}

// SAFETY: the handles are used by one thread at a time (the compute handle's), which cuBLAS
// and cuDNN allow from any thread, binding the context to it first.
unsafe impl Send for CudaHandles {}

impl Drop for CudaHandles {
    fn drop(&mut self) {
        // SAFETY: the handle was made by `new` and is freed once.
        unsafe {
            let _ = dnn::cudnnDestroy(self.cudnn);
        }
    }
}

impl CudaHandles {
    /// KataGo `CudaHandles::CudaHandles`: a non-blocking stream and the handles bound to it.
    pub(crate) fn new(ctx: &Arc<CudaContext>) -> Result<Self> {
        ctx.bind_to_thread().map_err(err)?;
        let (major, _) = ctx.compute_capability().map_err(err)?;
        let stream = ctx.new_stream().map_err(err)?;
        let blas = std::panic::catch_unwind(|| CudaBlas::new(Arc::clone(&stream)))
            .map_err(|_| err("the cuBLAS library could not be loaded"))?
            .map_err(err)?;
        let mut cudnn = std::ptr::null_mut();
        // SAFETY: cuDNN writes the handle.
        dnn_check(unsafe { dnn::cudnnCreate(&raw mut cudnn) }, "CudaHandles")?;
        // SAFETY: the stream lives as long as the handle (both in `self`).
        let set = unsafe { dnn::cudnnSetStream(cudnn, stream.cu_stream().cast()) };
        if let Err(e) = dnn_check(set, "CudaHandles") {
            // SAFETY: made just above.
            unsafe {
                let _ = dnn::cudnnDestroy(cudnn);
            }
            return Err(e);
        }
        let kernels = match Kernels::load(ctx) {
            Ok(k) => k,
            Err(e) => {
                // SAFETY: made just above.
                unsafe {
                    let _ = dnn::cudnnDestroy(cudnn);
                }
                return Err(e);
            }
        };
        Ok(Self {
            ctx: Arc::clone(ctx),
            stream,
            blas,
            cudnn,
            kernels,
            major_compute_capability: major,
            use_1x1_matmul_mode: None,
            mma_attention_enabled: false,
            mma_accumulation: MmaAccumulation::Fp16,
            fuse_residual_norm: true,
            combine_qkv: true,
        })
    }

    fn s(&self) -> &CudaStream {
        &self.stream
    }

    fn k(&self) -> &Kernels {
        &self.kernels
    }
}

/// Held while cuDNN picks convolution algorithms, which it keeps in a map of the process that is not
/// safe to change from two handles at once. KataGo 1.19.0 `gpuLibraryPlanningMutex`.
static PLANNING: Mutex<()> = Mutex::new(());

/// cuDNN tensor descriptors, one for each batch size, KataGo's
/// `ByBatchSize<cudnnTensorDescriptor_t>`.
pub(crate) struct TensorDescs(Vec<dnn::cudnnTensorDescriptor_t>);

// SAFETY: descriptors are plain data cuDNN reads from any thread.
unsafe impl Send for TensorDescs {}
// SAFETY: as for `Send`.
unsafe impl Sync for TensorDescs {}

impl Drop for TensorDescs {
    fn drop(&mut self) {
        for &d in &self.0 {
            // SAFETY: made by `CudnnManager` and freed once.
            unsafe {
                let _ = dnn::cudnnDestroyTensorDescriptor(d);
            }
        }
    }
}

impl TensorDescs {
    fn get(&self, batch_size: i32) -> dnn::cudnnTensorDescriptor_t {
        self.0[batch_size as usize - 1]
    }
}

/// The cuDNN data type of a buffer.
fn data_type(fp16: bool) -> dnn::cudnnDataType_t {
    if fp16 {
        dnn::cudnnDataType_t::CUDNN_DATA_HALF
    } else {
        dnn::cudnnDataType_t::CUDNN_DATA_FLOAT
    }
}

/// The cuDNN layout of a buffer.
fn tensor_format(nhwc: bool) -> dnn::cudnnTensorFormat_t {
    if nhwc {
        dnn::cudnnTensorFormat_t::CUDNN_TENSOR_NHWC
    } else {
        dnn::cudnnTensorFormat_t::CUDNN_TENSOR_NCHW
    }
}

/// KataGo `CudnnManager`: the tensor descriptors, shared by the layers of one model.
pub(crate) struct CudnnManager {
    /// The largest batch.
    pub(crate) max_batch_size: i32,
    /// The board width.
    pub(crate) nn_x_len: i32,
    /// The board height.
    pub(crate) nn_y_len: i32,
    descs: RefCell<HashMap<(i32, bool, bool), Arc<TensorDescs>>>,
}

impl CudnnManager {
    pub(crate) fn new(max_batch_size: i32, nn_x_len: i32, nn_y_len: i32) -> Self {
        Self {
            max_batch_size,
            nn_x_len,
            nn_y_len,
            descs: RefCell::new(HashMap::new()),
        }
    }

    /// KataGo `CudnnManager::getTensorDesc4DByBatchSize`.
    fn get_tensor_desc_4d_by_batch_size(
        &self,
        name: &str,
        channels: i32,
        fp16: bool,
        nhwc: bool,
    ) -> Result<Arc<TensorDescs>> {
        if let Some(d) = self.descs.borrow().get(&(channels, fp16, nhwc)) {
            return Ok(Arc::clone(d));
        }
        let mut descs = TensorDescs(Vec::new());
        for batch_size in 1..=self.max_batch_size {
            let mut d = std::ptr::null_mut();
            // SAFETY: cuDNN writes the descriptor.
            dnn_check(
                unsafe { dnn::cudnnCreateTensorDescriptor(&raw mut d) },
                name,
            )?;
            descs.0.push(d);
            // SAFETY: `d` was made just above.
            let set = unsafe {
                dnn::cudnnSetTensor4dDescriptor(
                    d,
                    tensor_format(nhwc),
                    data_type(fp16),
                    batch_size,
                    channels,
                    self.nn_y_len,
                    self.nn_x_len,
                )
            };
            dnn_check(set, name)?;
        }
        let descs = Arc::new(descs);
        self.descs
            .borrow_mut()
            .insert((channels, fp16, nhwc), Arc::clone(&descs));
        Ok(descs)
    }
}

/// KataGo `ScratchBuffers`, with its `SimpleAllocator<void*>`: device buffers by size in
/// bytes, reused.
pub(crate) struct ScratchBuffers {
    pub(crate) batch_xy_float_bytes: usize,
    pub(crate) batch_float_bytes: usize,
    pub(crate) batch_xy_bytes: usize,
    pub(crate) batch_bytes: usize,
    stream: Arc<CudaStream>,
    buffers: RefCell<HashMap<usize, Vec<DevBuf>>>,
    /// Whether the stream is recording a CUDA graph, when no memory may be allocated (not in
    /// KataGo, DIFFERENCES.md).
    recording: Cell<bool>,
}

impl ScratchBuffers {
    /// KataGo `ScratchBuffers::ScratchBuffers`.
    pub(crate) fn new(
        stream: &Arc<CudaStream>,
        max_batch_size: i32,
        nn_x_len: i32,
        nn_y_len: i32,
        fp16: bool,
    ) -> Self {
        let batch = max_batch_size as usize;
        let xy = (nn_x_len * nn_y_len) as usize;
        let elt = if fp16 { 2 } else { 4 };
        Self {
            batch_xy_float_bytes: batch * xy * 4,
            batch_float_bytes: batch * 4,
            batch_xy_bytes: batch * xy * elt,
            batch_bytes: batch * elt,
            stream: Arc::clone(stream),
            buffers: RefCell::new(HashMap::new()),
            recording: Cell::new(false),
        }
    }

    pub(crate) fn get_buf_size_xy(&self, channels: i32) -> usize {
        channels as usize * self.batch_xy_bytes
    }

    pub(crate) fn get_buf_size_xy_float(&self, channels: i32) -> usize {
        channels as usize * self.batch_xy_float_bytes
    }

    pub(crate) fn get_buf_size_float(&self, channels: i32) -> usize {
        channels as usize * self.batch_float_bytes
    }

    pub(crate) fn get_buf_size(&self, channels: i32) -> usize {
        channels as usize * self.batch_bytes
    }

    /// Marks the stream as recording a CUDA graph or not: while it is, [`Self::take`] fails
    /// rather than allocate.
    pub(crate) fn set_recording(&self, recording: bool) {
        self.recording.set(recording);
    }

    /// KataGo `SizedBuf<void*>(allocator, size)`.
    pub(crate) fn take(&self, size: usize) -> Result<SizedBuf<'_>> {
        let reused = self.buffers.borrow_mut().get_mut(&size).and_then(Vec::pop);
        let buf = match reused {
            Some(b) => b,
            None if self.recording.get() => {
                return Err(err("CUDA: memory asked for while recording a graph"));
            }
            None => DevBuf::malloc(&self.stream, size)?,
        };
        Ok(SizedBuf {
            size,
            buf: Some(buf),
            scratch: self,
        })
    }
}

/// KataGo `SizedBuf<void*>`: a scratch buffer, given back when dropped.
pub(crate) struct SizedBuf<'a> {
    size: usize,
    buf: Option<DevBuf>,
    scratch: &'a ScratchBuffers,
}

impl SizedBuf<'_> {
    /// Its address.
    pub(crate) fn buf(&self) -> DevPtr {
        self.buf.as_ref().map_or(0, |b| b.ptr)
    }
}

impl Drop for SizedBuf<'_> {
    fn drop(&mut self) {
        if let Some(buf) = self.buf.take() {
            self.scratch
                .buffers
                .borrow_mut()
                .entry(self.size)
                .or_default()
                .push(buf);
        }
    }
}

/// An owned cuDNN filter descriptor, KataGo's `OwnedDesc<cudnnFilterDescriptor_t>`.
struct FilterDesc(dnn::cudnnFilterDescriptor_t);

impl Drop for FilterDesc {
    fn drop(&mut self) {
        // SAFETY: made by `ConvLayer::new_cudnn` and freed once.
        unsafe {
            let _ = dnn::cudnnDestroyFilterDescriptor(self.0);
        }
    }
}

/// An owned cuDNN convolution descriptor.
struct ConvDesc(dnn::cudnnConvolutionDescriptor_t);

impl Drop for ConvDesc {
    fn drop(&mut self) {
        // SAFETY: made by `ConvLayer::new_cudnn` and freed once.
        unsafe {
            let _ = dnn::cudnnDestroyConvolutionDescriptor(self.0);
        }
    }
}

/// How a [`ConvLayer`] runs.
enum ConvPath {
    /// A 1x1 convolution as a cuBLAS GEMM over the batch's positions; the weights `[inC][outC]`.
    Matmul { spatial_size: i32, weights: DevBuf },
    /// A cuDNN convolution.
    Cudnn(Box<CudnnConv>),
}

/// The cuDNN objects of a convolution.
struct CudnnConv {
    input_descriptors: Arc<TensorDescs>,
    output_descriptors: Arc<TensorDescs>,
    filter_descriptor: FilterDesc,
    convolution_descriptor: ConvDesc,
    /// One for each batch size.
    convolution_algorithms: Vec<dnn::cudnnConvolutionFwdAlgo_t>,
    filter_buf: DevBuf,
}

// SAFETY: as `TensorDescs`.
unsafe impl Send for CudnnConv {}

/// KataGo `ConvLayer` (CUDA).
pub(crate) struct ConvLayer {
    name: String,
    pub(crate) in_channels: i32,
    pub(crate) out_channels: i32,
    using_fp16: bool,
    path: ConvPath,
}

impl ConvLayer {
    /// KataGo `ConvLayer::ConvLayer`.
    pub(crate) fn new(
        h: &CudaHandles,
        manager: &CudnnManager,
        desc: &ConvLayerDesc,
        use_fp16: bool,
        use_nhwc_in: bool,
        use_nhwc_out: bool,
    ) -> Result<Self> {
        let name = desc.name.clone();
        let (in_channels, out_channels) = (desc.in_channels, desc.out_channels);
        assert!(desc.conv_x_size % 2 == 1 && desc.conv_y_size % 2 == 1);
        // A 1x1 conv is a matmul, and cuBLAS is faster than cuDNN's conv in FP16 (tensor
        // cores). NHWC only.
        let mut use_1x1_matmul = false;
        if desc.conv_x_size == 1 && desc.conv_y_size == 1 && use_nhwc_in && use_nhwc_out {
            use_1x1_matmul = h.use_1x1_matmul_mode.unwrap_or(use_fp16);
        }
        let path = if use_1x1_matmul {
            // 1x1 conv weights are [outC, inC]; cuBLAS wants [inC, outC] in row-major notation.
            let (ic_n, oc_n) = (in_channels as usize, out_channels as usize);
            let mut w_t = vec![0.0; ic_n * oc_n];
            for oc in 0..oc_n {
                for ic in 0..ic_n {
                    w_t[oc + ic * oc_n] = desc.weights[oc * ic_n + ic];
                }
            }
            ConvPath::Matmul {
                spatial_size: manager.nn_x_len * manager.nn_y_len,
                weights: DevBuf::from_weights(&h.stream, &w_t, use_fp16)?,
            }
        } else {
            ConvPath::Cudnn(Box::new(Self::new_cudnn(
                h,
                manager,
                desc,
                use_fp16,
                use_nhwc_in,
                use_nhwc_out,
            )?))
        };
        Ok(Self {
            name,
            in_channels,
            out_channels,
            using_fp16: use_fp16,
            path,
        })
    }

    /// The cuDNN part of `ConvLayer::ConvLayer`.
    fn new_cudnn(
        h: &CudaHandles,
        manager: &CudnnManager,
        desc: &ConvLayerDesc,
        use_fp16: bool,
        use_nhwc_in: bool,
        use_nhwc_out: bool,
    ) -> Result<CudnnConv> {
        let name = desc.name.as_str();
        let (cy, cx) = (desc.conv_y_size, desc.conv_x_size);
        let (dy, dx) = (desc.dilation_y, desc.dilation_x);
        let padding_x = (cx / 2) * dx;
        let padding_y = (cy / 2) * dy;
        let input_descriptors = manager.get_tensor_desc_4d_by_batch_size(
            name,
            desc.in_channels,
            use_fp16,
            use_nhwc_in,
        )?;
        let output_descriptors = manager.get_tensor_desc_4d_by_batch_size(
            name,
            desc.out_channels,
            use_fp16,
            use_nhwc_out,
        )?;
        let filter_nhwc = use_nhwc_out && dy == 1 && dx == 1;

        let mut f = std::ptr::null_mut();
        // SAFETY: cuDNN writes the descriptor.
        dnn_check(
            unsafe { dnn::cudnnCreateFilterDescriptor(&raw mut f) },
            name,
        )?;
        let filter_descriptor = FilterDesc(f);
        // SAFETY: made just above.
        let set = unsafe {
            dnn::cudnnSetFilter4dDescriptor(
                f,
                data_type(use_fp16),
                tensor_format(filter_nhwc),
                desc.out_channels,
                desc.in_channels,
                cy,
                cx,
            )
        };
        dnn_check(set, name)?;

        // NVIDIA compute capability 7 is when we first hit Volta, with tensor cores.
        let tensor_cores_supported = h.major_compute_capability >= 7;
        let mut c = std::ptr::null_mut();
        // SAFETY: cuDNN writes the descriptor.
        dnn_check(
            unsafe { dnn::cudnnCreateConvolutionDescriptor(&raw mut c) },
            name,
        )?;
        let convolution_descriptor = ConvDesc(c);
        // SAFETY: made just above.
        let set = unsafe {
            dnn::cudnnSetConvolution2dDescriptor(
                c,
                padding_y,
                padding_x,
                1,
                1,
                dy,
                dx,
                dnn::cudnnConvolutionMode_t::CUDNN_CROSS_CORRELATION,
                data_type(use_fp16 && !tensor_cores_supported),
            )
        };
        dnn_check(set, name)?;
        if use_fp16 && tensor_cores_supported {
            // SAFETY: `c` is a convolution descriptor.
            let set = unsafe {
                dnn::cudnnSetConvolutionMathType(c, dnn::cudnnMathType_t::CUDNN_TENSOR_OP_MATH)
            };
            dnn_check(set, name)?;
        }

        let mut convolution_algorithms = Vec::new();
        for batch_size in 1..=manager.max_batch_size {
            if use_fp16 && dx <= 1 && dy <= 1 {
                convolution_algorithms.push(
                    dnn::cudnnConvolutionFwdAlgo_t::CUDNN_CONVOLUTION_FWD_ALGO_IMPLICIT_PRECOMP_GEMM,
                );
                continue;
            }
            const ALGO_COUNT: usize = 8; // CUDNN_CONVOLUTION_FWD_ALGO_COUNT
            // SAFETY: plain data cuDNN fills.
            let mut results = [unsafe { std::mem::zeroed::<dnn::cudnnConvolutionFwdAlgoPerf_t>() };
                2 * ALGO_COUNT];
            let mut returned = -1;
            let planning = PLANNING.lock().unwrap_or_else(PoisonError::into_inner);
            // SAFETY: the descriptors are alive; `results` has room for the count asked.
            let got = unsafe {
                dnn::cudnnGetConvolutionForwardAlgorithm_v7(
                    h.cudnn,
                    input_descriptors.get(batch_size),
                    f,
                    c,
                    output_descriptors.get(batch_size),
                    ALGO_COUNT as i32,
                    &raw mut returned,
                    results.as_mut_ptr(),
                )
            };
            drop(planning);
            dnn_check(got, name)?;
            if returned <= 0 {
                return Err(err(
                    "cudnnGetConvolutionForwardAlgorithm_v7 returned no algorithms?",
                ));
            }
            convolution_algorithms.push(results[0].algo);
        }

        assert_eq!(
            desc.weights.len(),
            (cy * cx * desc.in_channels * desc.out_channels) as usize
        );
        let filter_buf = if filter_nhwc {
            let (ic_n, oc_n) = (desc.in_channels as usize, desc.out_channels as usize);
            let (cy, cx) = (cy as usize, cx as usize);
            let mut t = vec![0.0; desc.weights.len()];
            for y in 0..cy {
                for x in 0..cx {
                    for ic in 0..ic_n {
                        for oc in 0..oc_n {
                            t[((oc * cy + y) * cx + x) * ic_n + ic] =
                                desc.weights[((oc * ic_n + ic) * cy + y) * cx + x];
                        }
                    }
                }
            }
            DevBuf::from_weights(&h.stream, &t, use_fp16)?
        } else {
            DevBuf::from_weights(&h.stream, &desc.weights, use_fp16)?
        };
        Ok(CudnnConv {
            input_descriptors,
            output_descriptors,
            filter_descriptor,
            convolution_descriptor,
            convolution_algorithms,
            filter_buf,
        })
    }

    /// KataGo `ConvLayer::requiredWorkspaceBytes`.
    pub(crate) fn required_workspace_bytes(
        &self,
        h: &CudaHandles,
        batch_size: i32,
    ) -> Result<usize> {
        let ConvPath::Cudnn(c) = &self.path else {
            return Ok(0);
        };
        let mut bytes = 0;
        // SAFETY: the descriptors are alive.
        let got = unsafe {
            dnn::cudnnGetConvolutionForwardWorkspaceSize(
                h.cudnn,
                c.input_descriptors.get(batch_size),
                c.filter_descriptor.0,
                c.convolution_descriptor.0,
                c.output_descriptors.get(batch_size),
                c.convolution_algorithms[batch_size as usize - 1],
                &raw mut bytes,
            )
        };
        dnn_check(got, &self.name)?;
        Ok(bytes)
    }

    /// KataGo `ConvLayer::apply`: into `output`, added to it when `accumulate`.
    #[expect(clippy::too_many_arguments, reason = "KataGo's arguments")]
    pub(crate) fn apply(
        &self,
        h: &CudaHandles,
        batch_size: i32,
        accumulate: bool,
        input: DevPtr,
        output: DevPtr,
        workspace: DevPtr,
        workspace_bytes: usize,
    ) -> Result<()> {
        match &self.path {
            ConvPath::Matmul {
                spatial_size,
                weights,
            } => {
                // out[outC, tokens] = W[outC, inC] x in[inC, tokens]; NHWC buffers are
                // [C, tokens] column-major.
                let tokens = batch_size * spatial_size;
                gemm(
                    h,
                    self.using_fp16,
                    &self.name,
                    (self.out_channels, tokens, self.in_channels),
                    weights.ptr,
                    input,
                    output,
                    accumulate,
                )
            }
            ConvPath::Cudnn(c) => {
                let alpha = 1.0f32;
                let beta = if accumulate { 1.0f32 } else { 0.0 };
                // SAFETY: the descriptors describe the buffers, which are the caller's, large
                // enough as KataGo's; the workspace is as large as asked.
                let r = unsafe {
                    dnn::cudnnConvolutionForward(
                        h.cudnn,
                        (&raw const alpha).cast(),
                        c.input_descriptors.get(batch_size),
                        input as *const std::ffi::c_void,
                        c.filter_descriptor.0,
                        c.filter_buf.ptr as *const std::ffi::c_void,
                        c.convolution_descriptor.0,
                        c.convolution_algorithms[batch_size as usize - 1],
                        workspace as *mut std::ffi::c_void,
                        workspace_bytes,
                        (&raw const beta).cast(),
                        c.output_descriptors.get(batch_size),
                        output as *mut std::ffi::c_void,
                    )
                };
                dnn_check(r, &self.name)
            }
        }
    }
}

/// KataGo's `cublasSgemm` and `cublasHgemm` calls: `C[m,n] = A[m,k] B[k,n]` column-major,
/// no transposes, `lda = m`, `ldb = k`, `ldc = m`, added to `C` when `accumulate`.
#[expect(clippy::too_many_arguments, reason = "the GEMM's arguments")]
fn gemm(
    h: &CudaHandles,
    fp16: bool,
    name: &str,
    (m, n, k): (i32, i32, i32),
    a: DevPtr,
    b: DevPtr,
    c: DevPtr,
    accumulate: bool,
) -> Result<()> {
    let op = cublasOperation_t::CUBLAS_OP_N;
    if !fp16 {
        let alpha = 1.0f32;
        let beta = if accumulate { 1.0f32 } else { 0.0 };
        // SAFETY: the buffers are the caller's, of these sizes as KataGo's.
        let s = unsafe {
            cublasSgemm_v2(
                *h.blas.handle(),
                op,
                op,
                m,
                n,
                k,
                &raw const alpha,
                a as *const f32,
                m,
                b as *const f32,
                k,
                &raw const beta,
                c as *mut f32,
                m,
            )
        };
        blas::check(s, name)
    } else {
        let hb = blas::half_blas()?;
        let alpha = HALF_ONE;
        let beta = if accumulate { HALF_ONE } else { HALF_ZERO };
        // SAFETY: as above.
        let s = unsafe {
            (hb.hgemm)(
                *h.blas.handle(),
                op,
                op,
                m,
                n,
                k,
                &raw const alpha,
                a as *const u16,
                m,
                b as *const u16,
                k,
                &raw const beta,
                c as *mut u16,
                m,
            )
        };
        blas::check(s, name)
    }
}

/// KataGo `BatchNormLayer` (CUDA), with its activation.
pub(crate) struct BatchNormLayer {
    pub(crate) num_channels: i32,
    activation: i32,
    xy: i32,
    using_fp16: bool,
    using_nhwc: bool,
    merged_scale_buf: DevBuf,
    merged_bias_buf: DevBuf,
}

impl BatchNormLayer {
    /// KataGo `BatchNormLayer::BatchNormLayer`.
    pub(crate) fn new(
        h: &CudaHandles,
        desc: &BatchNormLayerDesc,
        act: &ActivationLayerDesc,
        manager: &CudnnManager,
        use_fp16: bool,
        use_nhwc: bool,
    ) -> Result<Self> {
        let n = desc.num_channels as usize;
        assert_eq!(desc.merged_scale.len(), n);
        assert_eq!(desc.merged_bias.len(), n);
        Ok(Self {
            num_channels: desc.num_channels,
            activation: activation_code(act.activation),
            xy: manager.nn_x_len * manager.nn_y_len,
            using_fp16: use_fp16,
            using_nhwc: use_nhwc,
            merged_scale_buf: DevBuf::from_weights(&h.stream, &desc.merged_scale, use_fp16)?,
            merged_bias_buf: DevBuf::from_weights(&h.stream, &desc.merged_bias, use_fp16)?,
        })
    }

    /// KataGo `BatchNormLayer::apply`. `mask` may be 0.
    pub(crate) fn apply(
        &self,
        h: &CudaHandles,
        batch_size: i32,
        input: DevPtr,
        mask: DevPtr,
        output: DevPtr,
    ) -> Result<()> {
        let b = ScaleBiasBufs {
            input,
            out: output,
            scale: self.merged_scale_buf.ptr,
            biases: self.merged_bias_buf.ptr,
            mask,
        };
        let (k, s, half) = (h.k(), h.s(), self.using_fp16);
        let (c, xy, act) = (self.num_channels, self.xy, self.activation);
        if self.using_nhwc {
            hp::apply_c_scale_bias_nhwc(k, s, half, b, batch_size, xy, c, act)
        } else {
            hp::apply_c_scale_bias_nchw(k, s, half, b, batch_size, c, xy, act)
        }
    }
}

/// KataGo `MatMulLayer`.
pub(crate) struct MatMulLayer {
    name: String,
    pub(crate) in_channels: i32,
    pub(crate) out_channels: i32,
    using_fp16: bool,
    mat_buf: DevBuf,
}

impl MatMulLayer {
    /// KataGo `MatMulLayer::MatMulLayer`.
    pub(crate) fn new(h: &CudaHandles, desc: &MatMulLayerDesc, use_fp16: bool) -> Result<Self> {
        let mat_buf = if desc.in_channels > 0 && desc.out_channels > 0 {
            assert_eq!(
                desc.weights.len(),
                (desc.in_channels * desc.out_channels) as usize
            );
            DevBuf::from_weights(&h.stream, &desc.weights, use_fp16)?
        } else {
            DevBuf { _mem: None, ptr: 0 }
        };
        Ok(Self {
            name: desc.name.clone(),
            in_channels: desc.in_channels,
            out_channels: desc.out_channels,
            using_fp16: use_fp16,
            mat_buf,
        })
    }

    /// KataGo `MatMulLayer::apply`: into `output`, added to it when `accumulate`.
    pub(crate) fn apply(
        &self,
        h: &CudaHandles,
        batch_size: i32,
        input: DevPtr,
        output: DevPtr,
        accumulate: bool,
    ) -> Result<()> {
        assert!(self.in_channels > 0 && self.out_channels > 0);
        gemm(
            h,
            self.using_fp16,
            &self.name,
            (self.out_channels, batch_size, self.in_channels),
            self.mat_buf.ptr,
            input,
            output,
            accumulate,
        )
    }
}

/// KataGo `MatBiasLayer`, with its activation.
pub(crate) struct MatBiasLayer {
    num_channels: i32,
    using_fp16: bool,
    activation: i32,
    bias_buf: DevBuf,
}

impl MatBiasLayer {
    /// KataGo `MatBiasLayer::MatBiasLayer`.
    pub(crate) fn new(
        h: &CudaHandles,
        desc: &MatBiasLayerDesc,
        use_fp16: bool,
        activation: i32,
    ) -> Result<Self> {
        if desc.num_channels > 0 {
            assert_eq!(desc.weights.len(), desc.num_channels as usize);
        }
        Ok(Self {
            num_channels: desc.num_channels,
            using_fp16: use_fp16,
            activation,
            bias_buf: DevBuf::from_weights(&h.stream, &desc.weights, use_fp16)?,
        })
    }

    /// KataGo `MatBiasLayer::apply`.
    pub(crate) fn apply(&self, h: &CudaHandles, batch_size: i32, mat_buf: DevPtr) -> Result<()> {
        assert!(self.num_channels > 0);
        hp::add_c_bias_inplace_nc(
            h.k(),
            h.s(),
            self.using_fp16,
            mat_buf,
            self.bias_buf.ptr,
            batch_size,
            self.num_channels,
            self.activation,
        )
    }
}

/// The layout and precision a model's layers share, with the board size.
#[derive(Clone, Copy)]
pub(crate) struct Layout {
    /// fp16 buffers.
    pub(crate) fp16: bool,
    /// NHWC buffers.
    pub(crate) nhwc: bool,
}

/// KataGo `NormActConv`.
pub(crate) struct NormActConv {
    norm: BatchNormLayer,
    conv: ConvLayer,
    pub(crate) in_channels: i32,
    pub(crate) out_channels: i32,
}

impl NormActConv {
    /// KataGo `NormActConv::NormActConv`.
    fn new(
        h: &CudaHandles,
        m: &CudnnManager,
        norm: (&BatchNormLayerDesc, &ActivationLayerDesc),
        conv: &ConvLayerDesc,
        l: Layout,
    ) -> Result<Self> {
        let norm = BatchNormLayer::new(h, norm.0, norm.1, m, l.fp16, l.nhwc)?;
        let conv = ConvLayer::new(h, m, conv, l.fp16, l.nhwc, l.nhwc)?;
        assert_eq!(norm.num_channels, conv.in_channels);
        Ok(Self {
            in_channels: norm.num_channels,
            out_channels: conv.out_channels,
            norm,
            conv,
        })
    }

    fn required_workspace_bytes(&self, h: &CudaHandles, batch_size: i32) -> Result<usize> {
        self.conv.required_workspace_bytes(h, batch_size)
    }

    /// KataGo `NormActConv::apply`.
    #[expect(clippy::too_many_arguments, reason = "KataGo's arguments")]
    fn apply(
        &self,
        h: &CudaHandles,
        batch_size: i32,
        accumulate: bool,
        in_buf: DevPtr,
        in_scratch_buf: DevPtr,
        out_buf: DevPtr,
        mask: DevPtr,
        ws: Workspace,
    ) -> Result<()> {
        self.norm
            .apply(h, batch_size, in_buf, mask, in_scratch_buf)?;
        self.conv.apply(
            h,
            batch_size,
            accumulate,
            in_scratch_buf,
            out_buf,
            ws.buf,
            ws.bytes,
        )
    }
}

/// KataGo's `workspaceBuf` and `workspaceBytes`.
#[derive(Clone, Copy)]
pub(crate) struct Workspace {
    /// The buffer.
    pub(crate) buf: DevPtr,
    /// Its size.
    pub(crate) bytes: usize,
}

/// The masks KataGo's blocks and heads take: `maskBuf` (0 when the board fills the net),
/// `maskFloatBuf` and `maskSumBuf`.
#[derive(Clone, Copy)]
pub(crate) struct Masks {
    /// The mask in the buffers' precision, or 0.
    pub(crate) mask: DevPtr,
    /// The mask in floats, or 0.
    pub(crate) mask_float: DevPtr,
    /// The mask's sum for each batch element.
    pub(crate) mask_sum: DevPtr,
}

/// KataGo `ResidualBlock`.
struct ResidualBlock {
    norm_act_conv1: NormActConv,
    norm_act_conv2: NormActConv,
}

impl ResidualBlock {
    fn new(h: &CudaHandles, m: &CudnnManager, d: &ResidualBlockDesc, l: Layout) -> Result<Self> {
        Ok(Self {
            norm_act_conv1: NormActConv::new(
                h,
                m,
                (&d.pre_bn, &d.pre_activation),
                &d.regular_conv,
                l,
            )?,
            norm_act_conv2: NormActConv::new(
                h,
                m,
                (&d.mid_bn, &d.mid_activation),
                &d.final_conv,
                l,
            )?,
        })
    }

    fn required_workspace_bytes(&self, h: &CudaHandles, batch_size: i32) -> Result<usize> {
        Ok(self
            .norm_act_conv1
            .required_workspace_bytes(h, batch_size)?
            .max(
                self.norm_act_conv2
                    .required_workspace_bytes(h, batch_size)?,
            ))
    }

    #[expect(clippy::too_many_arguments, reason = "KataGo's arguments")]
    fn apply(
        &self,
        h: &CudaHandles,
        scratch: &ScratchBuffers,
        batch_size: i32,
        trunk: DevPtr,
        trunk_scratch: DevPtr,
        mask: DevPtr,
        ws: Workspace,
    ) -> Result<()> {
        let mid_in = scratch.take(scratch.get_buf_size_xy(self.norm_act_conv1.out_channels))?;
        let mid_scratch =
            scratch.take(scratch.get_buf_size_xy(self.norm_act_conv1.out_channels))?;
        self.norm_act_conv1.apply(
            h,
            batch_size,
            false,
            trunk,
            trunk_scratch,
            mid_in.buf(),
            mask,
            ws,
        )?;
        self.norm_act_conv2.apply(
            h,
            batch_size,
            true,
            mid_in.buf(),
            mid_scratch.buf(),
            trunk,
            mask,
            ws,
        )
    }
}

/// KataGo `GlobalPoolingResidualBlock`.
struct GlobalPoolingResidualBlock {
    pre_bn: BatchNormLayer,
    regular_conv: ConvLayer,
    gpool_conv: ConvLayer,
    gpool_bn: BatchNormLayer,
    gpool_to_bias_mul: MatMulLayer,
    norm_act_conv2: NormActConv,
    xy: i32,
    regular_channels: i32,
    gpool_channels: i32,
    layout: Layout,
}

impl GlobalPoolingResidualBlock {
    fn new(
        h: &CudaHandles,
        m: &CudnnManager,
        d: &GlobalPoolingResidualBlockDesc,
        l: Layout,
    ) -> Result<Self> {
        Ok(Self {
            pre_bn: BatchNormLayer::new(h, &d.pre_bn, &d.pre_activation, m, l.fp16, l.nhwc)?,
            regular_conv: ConvLayer::new(h, m, &d.regular_conv, l.fp16, l.nhwc, l.nhwc)?,
            gpool_conv: ConvLayer::new(h, m, &d.gpool_conv, l.fp16, l.nhwc, l.nhwc)?,
            gpool_bn: BatchNormLayer::new(h, &d.gpool_bn, &d.gpool_activation, m, l.fp16, l.nhwc)?,
            gpool_to_bias_mul: MatMulLayer::new(h, &d.gpool_to_bias_mul, l.fp16)?,
            norm_act_conv2: NormActConv::new(
                h,
                m,
                (&d.mid_bn, &d.mid_activation),
                &d.final_conv,
                l,
            )?,
            xy: m.nn_x_len * m.nn_y_len,
            regular_channels: d.regular_conv.out_channels,
            gpool_channels: d.gpool_conv.out_channels,
            layout: l,
        })
    }

    fn required_workspace_bytes(&self, h: &CudaHandles, batch_size: i32) -> Result<usize> {
        let mut bytes = self.regular_conv.required_workspace_bytes(h, batch_size)?;
        bytes = bytes.max(self.gpool_conv.required_workspace_bytes(h, batch_size)?);
        bytes = bytes.max(
            self.norm_act_conv2
                .required_workspace_bytes(h, batch_size)?,
        );
        Ok(bytes.max(4 * (batch_size * self.gpool_channels * self.xy) as usize))
    }

    #[expect(clippy::too_many_arguments, reason = "KataGo's arguments")]
    fn apply(
        &self,
        h: &CudaHandles,
        scratch: &ScratchBuffers,
        batch_size: i32,
        trunk: DevPtr,
        trunk_scratch: DevPtr,
        masks: Masks,
        ws: Workspace,
    ) -> Result<()> {
        let (rc, gc) = (self.regular_channels, self.gpool_channels);
        let regular_out = scratch.take(scratch.get_buf_size_xy(rc))?;
        let regular_scratch = scratch.take(scratch.get_buf_size_xy(rc))?;
        let gpool_out = scratch.take(scratch.get_buf_size_xy(gc))?;
        let gpool_out2 = scratch.take(scratch.get_buf_size_xy(gc))?;
        let gpool_concat = scratch.take(scratch.get_buf_size(gc * 3))?;
        let gpool_bias = scratch.take(scratch.get_buf_size(rc))?;
        let mask = masks.mask;

        self.pre_bn
            .apply(h, batch_size, trunk, mask, trunk_scratch)?;
        self.regular_conv.apply(
            h,
            batch_size,
            false,
            trunk_scratch,
            regular_out.buf(),
            ws.buf,
            ws.bytes,
        )?;
        self.gpool_conv.apply(
            h,
            batch_size,
            false,
            trunk_scratch,
            gpool_out.buf(),
            ws.buf,
            ws.bytes,
        )?;
        self.gpool_bn
            .apply(h, batch_size, gpool_out.buf(), mask, gpool_out2.buf())?;

        let (k, s, half) = (h.k(), h.s(), self.layout.fp16);
        if self.layout.nhwc {
            hp::pool_rows_gpool_nhwc(
                k,
                s,
                half,
                gpool_out2.buf(),
                gpool_concat.buf(),
                batch_size,
                self.xy,
                gc,
                mask,
                masks.mask_sum,
            )?;
        } else {
            hp::pool_rows_gpool_nchw(
                k,
                s,
                half,
                gpool_out2.buf(),
                gpool_concat.buf(),
                batch_size,
                gc,
                self.xy,
                mask,
                masks.mask_sum,
            )?;
        }
        self.gpool_to_bias_mul
            .apply(h, batch_size, gpool_concat.buf(), gpool_bias.buf(), false)?;
        if self.layout.nhwc {
            hp::add_nc_bias_inplace_nhwc(
                k,
                s,
                half,
                regular_out.buf(),
                gpool_bias.buf(),
                batch_size,
                self.xy,
                rc,
            )?;
        } else {
            hp::add_nc_bias_inplace_nchw(
                k,
                s,
                half,
                regular_out.buf(),
                gpool_bias.buf(),
                batch_size,
                rc,
                self.xy,
            )?;
        }
        self.norm_act_conv2.apply(
            h,
            batch_size,
            true,
            regular_out.buf(),
            regular_scratch.buf(),
            trunk,
            mask,
            ws,
        )
    }
}

/// KataGo `NestedBottleneckResidualBlock`.
struct NestedBottleneckResidualBlock {
    norm_act_conv1: NormActConv,
    blocks: BlockStack,
    norm_act_conv2: NormActConv,
}

impl NestedBottleneckResidualBlock {
    fn new(
        h: &CudaHandles,
        m: &CudnnManager,
        d: &NestedBottleneckResidualBlockDesc,
        l: Layout,
    ) -> Result<Self> {
        Ok(Self {
            norm_act_conv1: NormActConv::new(h, m, (&d.pre_bn, &d.pre_activation), &d.pre_conv, l)?,
            blocks: BlockStack::new(h, m, d.pre_conv.out_channels, &d.blocks, l)?,
            norm_act_conv2: NormActConv::new(
                h,
                m,
                (&d.post_bn, &d.post_activation),
                &d.post_conv,
                l,
            )?,
        })
    }

    fn required_workspace_bytes(&self, h: &CudaHandles, batch_size: i32) -> Result<usize> {
        Ok(self
            .norm_act_conv1
            .required_workspace_bytes(h, batch_size)?
            .max(self.blocks.required_workspace_bytes(h, batch_size)?)
            .max(
                self.norm_act_conv2
                    .required_workspace_bytes(h, batch_size)?,
            ))
    }

    #[expect(clippy::too_many_arguments, reason = "KataGo's arguments")]
    fn apply(
        &self,
        h: &CudaHandles,
        scratch: &ScratchBuffers,
        batch_size: i32,
        trunk: DevPtr,
        trunk_scratch: DevPtr,
        masks: Masks,
        ws: Workspace,
    ) -> Result<()> {
        let c = self.norm_act_conv1.out_channels;
        let mid = scratch.take(scratch.get_buf_size_xy(c))?;
        let mid_scratch = scratch.take(scratch.get_buf_size_xy(c))?;
        assert_eq!(c, self.norm_act_conv2.in_channels);
        self.norm_act_conv1.apply(
            h,
            batch_size,
            false,
            trunk,
            trunk_scratch,
            mid.buf(),
            masks.mask,
            ws,
        )?;
        self.blocks.apply(
            h,
            scratch,
            batch_size,
            masks,
            mid.buf(),
            mid_scratch.buf(),
            ws,
        )?;
        self.norm_act_conv2.apply(
            h,
            batch_size,
            true,
            mid.buf(),
            mid_scratch.buf(),
            trunk,
            masks.mask,
            ws,
        )
    }
}

/// One block of a [`BlockStack`], KataGo's `pair<int, unique_ptr_void>`.
enum BlockLayer {
    Ordinary(Box<ResidualBlock>),
    GlobalPooling(Box<GlobalPoolingResidualBlock>),
    NestedBottleneck(Box<NestedBottleneckResidualBlock>),
    TransformerAttention(Box<TransformerAttentionBlock>),
    TransformerFfn(Box<TransformerFfnBlock>),
}

/// KataGo `BlockStack`.
pub(crate) struct BlockStack {
    blocks: Vec<BlockLayer>,
    trunk_num_channels: i32,
    xy: i32,
    using_fp16: bool,
}

impl BlockStack {
    /// KataGo `BlockStack::BlockStack`.
    fn new(
        h: &CudaHandles,
        m: &CudnnManager,
        trunk_channels: i32,
        desc_blocks: &[Block],
        l: Layout,
    ) -> Result<Self> {
        let mut blocks = Vec::new();
        for b in desc_blocks {
            blocks.push(match b {
                Block::Ordinary(d) => {
                    BlockLayer::Ordinary(Box::new(ResidualBlock::new(h, m, d, l)?))
                }
                Block::GlobalPooling(d) => BlockLayer::GlobalPooling(Box::new(
                    GlobalPoolingResidualBlock::new(h, m, d, l)?,
                )),
                Block::NestedBottleneck(d) => BlockLayer::NestedBottleneck(Box::new(
                    NestedBottleneckResidualBlock::new(h, m, d, l)?,
                )),
                Block::TransformerAttention(d) => BlockLayer::TransformerAttention(Box::new(
                    TransformerAttentionBlock::new(h, d, (m.nn_x_len, m.nn_y_len), l.fp16, l.nhwc)?,
                )),
                Block::TransformerFfn(d) => BlockLayer::TransformerFfn(Box::new(
                    TransformerFfnBlock::new(h, d, m.nn_x_len * m.nn_y_len, l.fp16, l.nhwc)?,
                )),
            });
        }
        Ok(Self {
            blocks,
            trunk_num_channels: trunk_channels,
            xy: m.nn_x_len * m.nn_y_len,
            using_fp16: l.fp16,
        })
    }

    /// KataGo `BlockStack::requiredWorkspaceBytes`.
    fn required_workspace_bytes(&self, h: &CudaHandles, batch_size: i32) -> Result<usize> {
        let mut bytes = 0;
        for b in &self.blocks {
            let need = match b {
                BlockLayer::Ordinary(b) => b.required_workspace_bytes(h, batch_size)?,
                BlockLayer::GlobalPooling(b) => b.required_workspace_bytes(h, batch_size)?,
                BlockLayer::NestedBottleneck(b) => b.required_workspace_bytes(h, batch_size)?,
                // KataGo's transformer blocks need no workspace.
                BlockLayer::TransformerAttention(_) | BlockLayer::TransformerFfn(_) => 0,
            };
            bytes = bytes.max(need);
        }
        Ok(bytes)
    }

    /// KataGo `BlockStack::apply`.
    #[expect(clippy::too_many_arguments, reason = "KataGo's arguments")]
    fn apply(
        &self,
        h: &CudaHandles,
        scratch: &ScratchBuffers,
        batch_size: i32,
        masks: Masks,
        trunk: DevPtr,
        trunk_scratch: DevPtr,
        ws: Workspace,
    ) -> Result<()> {
        // Consecutive transformer blocks on the masked path defer each block's residual add
        // and fuse it into the next block's pre-norm. `pending` is the deferred delta (in
        // trunkScratch) when there is one, added into trunk before anything else reads it.
        let mut pending: DevPtr = 0;
        let flush = |pending: &mut DevPtr| -> Result<()> {
            if *pending == 0 {
                return Ok(());
            }
            hp::masked_residual_add_nhwc(
                h.k(),
                h.s(),
                self.using_fp16,
                trunk,
                *pending,
                masks.mask,
                batch_size,
                self.xy,
                self.trunk_num_channels,
            )?;
            *pending = 0;
            Ok(())
        };
        let fuse = h.fuse_residual_norm;
        for b in &self.blocks {
            let bufs = (trunk, trunk_scratch, masks.mask);
            match b {
                BlockLayer::Ordinary(b) => {
                    flush(&mut pending)?;
                    b.apply(h, scratch, batch_size, trunk, trunk_scratch, masks.mask, ws)?;
                }
                BlockLayer::GlobalPooling(b) => {
                    flush(&mut pending)?;
                    b.apply(h, scratch, batch_size, trunk, trunk_scratch, masks, ws)?;
                }
                BlockLayer::NestedBottleneck(b) => {
                    flush(&mut pending)?;
                    b.apply(h, scratch, batch_size, trunk, trunk_scratch, masks, ws)?;
                }
                BlockLayer::TransformerAttention(b) => {
                    b.apply(h, scratch, batch_size, bufs, fuse.then_some(&mut pending))?;
                }
                BlockLayer::TransformerFfn(b) => {
                    b.apply(h, scratch, batch_size, bufs, fuse.then_some(&mut pending))?;
                }
            }
        }
        flush(&mut pending)
    }
}

/// KataGo `SGFMetadataEncoder`.
pub(crate) struct SgfMetadataEncoder {
    mul1: MatMulLayer,
    bias1: MatBiasLayer,
    mul2: MatMulLayer,
    bias2: MatBiasLayer,
    mul3: MatMulLayer,
}

impl SgfMetadataEncoder {
    fn new(h: &CudaHandles, d: &SgfMetadataEncoderDesc, fp16: bool) -> Result<Self> {
        Ok(Self {
            mul1: MatMulLayer::new(h, &d.mul1, fp16)?,
            bias1: MatBiasLayer::new(h, &d.bias1, fp16, activation_code(d.act1.activation))?,
            mul2: MatMulLayer::new(h, &d.mul2, fp16)?,
            bias2: MatBiasLayer::new(h, &d.bias2, fp16, activation_code(d.act2.activation))?,
            mul3: MatMulLayer::new(h, &d.mul3, fp16)?,
        })
    }

    /// KataGo `SGFMetadataEncoder::apply`.
    fn apply(
        &self,
        h: &CudaHandles,
        scratch: &ScratchBuffers,
        batch_size: i32,
        input: DevPtr,
        output: DevPtr,
    ) -> Result<()> {
        let c = self.mul1.out_channels.max(self.mul2.out_channels);
        let internal1 = scratch.take(scratch.get_buf_size_float(c))?;
        let internal2 = scratch.take(scratch.get_buf_size_float(c))?;
        self.mul1
            .apply(h, batch_size, input, internal1.buf(), false)?;
        self.bias1.apply(h, batch_size, internal1.buf())?;
        self.mul2
            .apply(h, batch_size, internal1.buf(), internal2.buf(), false)?;
        self.bias2.apply(h, batch_size, internal2.buf())?;
        self.mul3
            .apply(h, batch_size, internal2.buf(), output, false)
    }
}

/// KataGo `Trunk`.
pub(crate) struct Trunk {
    pub(crate) trunk_num_channels: i32,
    xy: i32,
    layout: Layout,
    initial_conv: ConvLayer,
    initial_mat_mul: MatMulLayer,
    pub(crate) sgf_metadata_encoder: Option<SgfMetadataEncoder>,
    blocks: BlockStack,
    trunk_tip: TrunkTipLayer,
}

/// KataGo's `trunkTipBN` or `trunkTipRMSNorm`, by `trunkNormKind`.
enum TrunkTipLayer {
    BatchNorm(BatchNormLayer),
    RmsNorm(RmsNormLayer),
}

impl Trunk {
    /// KataGo `Trunk::Trunk`.
    pub(crate) fn new(
        h: &CudaHandles,
        m: &CudnnManager,
        desc: &TrunkDesc,
        inputs_use_nhwc: bool,
        l: Layout,
    ) -> Result<Self> {
        let max = m.max_batch_size;
        for c in [
            desc.trunk_num_channels,
            desc.mid_num_channels,
            desc.regular_num_channels,
            desc.gpool_num_channels,
        ] {
            check_buffer_size(max, m.nn_x_len, m.nn_y_len, c)?;
        }
        let blocks = BlockStack::new(h, m, desc.trunk_num_channels, &desc.blocks, l)?;
        let initial_conv =
            ConvLayer::new(h, m, &desc.initial_conv, l.fp16, inputs_use_nhwc, l.nhwc)?;
        let initial_mat_mul = MatMulLayer::new(h, &desc.initial_mat_mul, l.fp16)?;
        let sgf_metadata_encoder = match &desc.sgf_metadata_encoder {
            Some(d) if desc.meta_encoder_version > 0 => {
                let e = SgfMetadataEncoder::new(h, d, l.fp16)?;
                assert_eq!(e.mul3.out_channels, initial_mat_mul.out_channels);
                Some(e)
            }
            _ => None,
        };
        let trunk_tip = match &desc.trunk_tip {
            TrunkTip::BatchNorm(bn) => TrunkTipLayer::BatchNorm(BatchNormLayer::new(
                h,
                bn,
                &desc.trunk_tip_activation,
                m,
                l.fp16,
                l.nhwc,
            )?),
            TrunkTip::RmsNorm(norm) => TrunkTipLayer::RmsNorm(RmsNormLayer::new(
                h,
                norm,
                activation_code(desc.trunk_tip_activation.activation),
                m.nn_x_len * m.nn_y_len,
                l.fp16,
                l.nhwc,
            )?),
        };
        Ok(Self {
            trunk_num_channels: desc.trunk_num_channels,
            xy: m.nn_x_len * m.nn_y_len,
            layout: l,
            initial_conv,
            initial_mat_mul,
            sgf_metadata_encoder,
            blocks,
            trunk_tip,
        })
    }

    /// KataGo `Trunk::requiredWorkspaceBytes`.
    pub(crate) fn required_workspace_bytes(
        &self,
        h: &CudaHandles,
        batch_size: i32,
    ) -> Result<usize> {
        Ok(self
            .initial_conv
            .required_workspace_bytes(h, batch_size)?
            .max(self.blocks.required_workspace_bytes(h, batch_size)?))
    }

    /// Adds `bias` (one value per channel) into `buf` at every position.
    fn add_nc_bias(
        &self,
        h: &CudaHandles,
        batch_size: i32,
        buf: DevPtr,
        bias: DevPtr,
    ) -> Result<()> {
        let (k, s, half, c) = (h.k(), h.s(), self.layout.fp16, self.trunk_num_channels);
        if self.layout.nhwc {
            hp::add_nc_bias_inplace_nhwc(k, s, half, buf, bias, batch_size, self.xy, c)
        } else {
            hp::add_nc_bias_inplace_nchw(k, s, half, buf, bias, batch_size, c, self.xy)
        }
    }

    /// KataGo `Trunk::apply`.
    #[expect(clippy::too_many_arguments, reason = "KataGo's arguments")]
    pub(crate) fn apply(
        &self,
        h: &CudaHandles,
        scratch: &ScratchBuffers,
        batch_size: i32,
        input: DevPtr,
        input_global: DevPtr,
        input_meta: DevPtr,
        masks: Masks,
        trunk: DevPtr,
        ws: Workspace,
    ) -> Result<()> {
        let trunk_scratch = scratch.take(scratch.get_buf_size_xy(self.trunk_num_channels))?;
        // Feed the conv into trunkScratch, not trunk.
        self.initial_conv.apply(
            h,
            batch_size,
            false,
            input,
            trunk_scratch.buf(),
            ws.buf,
            ws.bytes,
        )?;
        // Feed the matmul into trunk, then accumulate it into trunkScratch, broadcasting.
        self.initial_mat_mul
            .apply(h, batch_size, input_global, trunk, false)?;
        self.add_nc_bias(h, batch_size, trunk_scratch.buf(), trunk)?;
        if let Some(enc) = &self.sgf_metadata_encoder {
            assert_ne!(input_meta, 0);
            enc.apply(h, scratch, batch_size, input_meta, trunk)?;
            self.add_nc_bias(h, batch_size, trunk_scratch.buf(), trunk)?;
        } else {
            assert_eq!(input_meta, 0);
        }
        // Flip trunk and trunkScratch so that the result gets accumulated in trunkScratch.
        self.blocks.apply(
            h,
            scratch,
            batch_size,
            masks,
            trunk_scratch.buf(),
            trunk,
            ws,
        )?;
        // And now with the final norm port it from trunkScratch to trunk.
        match &self.trunk_tip {
            TrunkTipLayer::BatchNorm(bn) => {
                bn.apply(h, batch_size, trunk_scratch.buf(), masks.mask, trunk)
            }
            TrunkTipLayer::RmsNorm(norm) => norm.apply(
                h,
                scratch,
                batch_size,
                trunk_scratch.buf(),
                trunk,
                masks.mask,
                masks.mask_sum,
            ),
        }
    }
}

/// KataGo `PolicyHead`.
pub(crate) struct PolicyHead {
    model_version: i32,
    xy: i32,
    p1_channels: i32,
    g1_channels: i32,
    pub(crate) p2_channels: i32,
    layout: Layout,
    p1_conv: ConvLayer,
    g1_conv: ConvLayer,
    g1_bn: BatchNormLayer,
    gpool_to_bias_mul: MatMulLayer,
    p1_bn: BatchNormLayer,
    p2_conv: ConvLayer,
    gpool_to_pass_mul: MatMulLayer,
    gpool_to_pass_bias: Option<MatBiasLayer>,
    gpool_to_pass_mul2: Option<MatMulLayer>,
}

impl PolicyHead {
    /// KataGo `PolicyHead::PolicyHead`: past the first convolutions, in floats.
    pub(crate) fn new(
        h: &CudaHandles,
        m: &CudnnManager,
        d: &PolicyHeadDesc,
        l: Layout,
    ) -> Result<Self> {
        let pass_act = d
            .pass_activation
            .as_ref()
            .map_or(hp::ACTIVATION_IDENTITY, |a| activation_code(a.activation));
        Ok(Self {
            model_version: d.model_version,
            xy: m.nn_x_len * m.nn_y_len,
            p1_channels: d.p1_conv.out_channels,
            g1_channels: d.g1_conv.out_channels,
            p2_channels: d.p2_conv.out_channels,
            layout: l,
            p1_conv: ConvLayer::new(h, m, &d.p1_conv, l.fp16, l.nhwc, l.nhwc)?,
            g1_conv: ConvLayer::new(h, m, &d.g1_conv, l.fp16, l.nhwc, l.nhwc)?,
            g1_bn: BatchNormLayer::new(h, &d.g1_bn, &d.g1_activation, m, l.fp16, l.nhwc)?,
            gpool_to_bias_mul: MatMulLayer::new(h, &d.gpool_to_bias_mul, false)?,
            p1_bn: BatchNormLayer::new(h, &d.p1_bn, &d.p1_activation, m, false, l.nhwc)?,
            p2_conv: ConvLayer::new(h, m, &d.p2_conv, false, l.nhwc, l.nhwc)?,
            gpool_to_pass_mul: MatMulLayer::new(h, &d.gpool_to_pass_mul, false)?,
            gpool_to_pass_bias: d
                .gpool_to_pass_bias
                .as_ref()
                .map(|b| MatBiasLayer::new(h, b, false, pass_act))
                .transpose()?,
            gpool_to_pass_mul2: d
                .gpool_to_pass_mul2
                .as_ref()
                .map(|m2| MatMulLayer::new(h, m2, false))
                .transpose()?,
        })
    }

    /// KataGo `PolicyHead::requiredWorkspaceBytes`.
    pub(crate) fn required_workspace_bytes(
        &self,
        h: &CudaHandles,
        batch_size: i32,
    ) -> Result<usize> {
        Ok(self
            .p1_conv
            .required_workspace_bytes(h, batch_size)?
            .max(self.g1_conv.required_workspace_bytes(h, batch_size)?)
            .max(self.p2_conv.required_workspace_bytes(h, batch_size)?)
            .max(4 * (batch_size * self.g1_channels * self.xy) as usize))
    }

    /// KataGo `PolicyHead::apply`.
    #[expect(clippy::too_many_arguments, reason = "KataGo's arguments")]
    pub(crate) fn apply(
        &self,
        h: &CudaHandles,
        scratch: &ScratchBuffers,
        batch_size: i32,
        masks: Masks,
        trunk: DevPtr,
        policy_pass: DevPtr,
        policy: DevPtr,
        ws: Workspace,
    ) -> Result<()> {
        let (p1c, g1c, xy) = (self.p1_channels, self.g1_channels, self.xy);
        // Need to hold floats, not just halfs.
        let p1_out = scratch.take(scratch.get_buf_size_xy_float(p1c))?;
        let p1_out2 = scratch.take(scratch.get_buf_size_xy_float(p1c))?;
        let g1_out = scratch.take(scratch.get_buf_size_xy(g1c))?;
        let g1_out2 = scratch.take(scratch.get_buf_size_xy(g1c))?;
        let g1_concat = scratch.take(scratch.get_buf_size_float(g1c * 3))?;
        let g1_bias = scratch.take(scratch.get_buf_size_float(p1c))?;
        let p1_pass = scratch.take(scratch.get_buf_size_float(p1c))?;

        self.p1_conv
            .apply(h, batch_size, false, trunk, p1_out.buf(), ws.buf, ws.bytes)?;
        self.g1_conv
            .apply(h, batch_size, false, trunk, g1_out.buf(), ws.buf, ws.bytes)?;
        self.g1_bn
            .apply(h, batch_size, g1_out.buf(), masks.mask, g1_out2.buf())?;

        let (k, s, nhwc) = (h.k(), h.s(), self.layout.nhwc);
        let pooled = if self.layout.fp16 {
            hp::copy_from_half(k, s, g1_out2.buf(), ws.buf, batch_size * g1c * xy)?;
            ws.buf
        } else {
            g1_out2.buf()
        };
        if nhwc {
            hp::pool_rows_gpool_nhwc(
                k,
                s,
                false,
                pooled,
                g1_concat.buf(),
                batch_size,
                xy,
                g1c,
                masks.mask_float,
                masks.mask_sum,
            )?;
        } else {
            hp::pool_rows_gpool_nchw(
                k,
                s,
                false,
                pooled,
                g1_concat.buf(),
                batch_size,
                g1c,
                xy,
                masks.mask_float,
                masks.mask_sum,
            )?;
        }
        self.gpool_to_bias_mul
            .apply(h, batch_size, g1_concat.buf(), g1_bias.buf(), false)?;

        let (a, b) = if self.layout.fp16 {
            hp::copy_from_half(k, s, p1_out.buf(), p1_out2.buf(), batch_size * p1c * xy)?;
            (p1_out2.buf(), p1_out.buf())
        } else {
            (p1_out.buf(), p1_out2.buf())
        };
        if nhwc {
            hp::add_nc_bias_inplace_nhwc(k, s, false, a, g1_bias.buf(), batch_size, xy, p1c)?;
        } else {
            hp::add_nc_bias_inplace_nchw(k, s, false, a, g1_bias.buf(), batch_size, p1c, xy)?;
        }
        self.p1_bn.apply(h, batch_size, a, masks.mask_float, b)?;
        self.p2_conv
            .apply(h, batch_size, false, b, policy, ws.buf, ws.bytes)?;

        match (
            self.model_version >= 15,
            &self.gpool_to_pass_bias,
            &self.gpool_to_pass_mul2,
        ) {
            (true, Some(bias), Some(mul2)) => {
                self.gpool_to_pass_mul.apply(
                    h,
                    batch_size,
                    g1_concat.buf(),
                    p1_pass.buf(),
                    false,
                )?;
                bias.apply(h, batch_size, p1_pass.buf())?;
                mul2.apply(h, batch_size, p1_pass.buf(), policy_pass, false)
            }
            (true, _, _) => Err(err("policy head of version 15 lacks its pass layers")),
            (false, _, _) => {
                self.gpool_to_pass_mul
                    .apply(h, batch_size, g1_concat.buf(), policy_pass, false)
            }
        }
    }
}

/// KataGo `ValueHead`.
pub(crate) struct ValueHead {
    xy: i32,
    v1_channels: i32,
    v2_channels: i32,
    pub(crate) value_channels: i32,
    pub(crate) score_value_channels: i32,
    pub(crate) ownership_channels: i32,
    layout: Layout,
    v1_conv: ConvLayer,
    v1_bn: BatchNormLayer,
    v2_mul: MatMulLayer,
    v2_bias: MatBiasLayer,
    v3_mul: MatMulLayer,
    v3_bias: MatBiasLayer,
    sv3_mul: MatMulLayer,
    sv3_bias: MatBiasLayer,
    v_ownership_conv: ConvLayer,
}

impl ValueHead {
    /// KataGo `ValueHead::ValueHead`: past the pooling, in floats.
    pub(crate) fn new(
        h: &CudaHandles,
        m: &CudnnManager,
        d: &ValueHeadDesc,
        l: Layout,
    ) -> Result<Self> {
        let identity = hp::ACTIVATION_IDENTITY;
        Ok(Self {
            xy: m.nn_x_len * m.nn_y_len,
            v1_channels: d.v1_conv.out_channels,
            v2_channels: d.v2_mul.out_channels,
            value_channels: d.v3_mul.out_channels,
            score_value_channels: d.sv3_mul.out_channels,
            ownership_channels: d.v_ownership_conv.out_channels,
            layout: l,
            v1_conv: ConvLayer::new(h, m, &d.v1_conv, l.fp16, l.nhwc, l.nhwc)?,
            v1_bn: BatchNormLayer::new(h, &d.v1_bn, &d.v1_activation, m, l.fp16, l.nhwc)?,
            v2_mul: MatMulLayer::new(h, &d.v2_mul, false)?,
            v2_bias: MatBiasLayer::new(
                h,
                &d.v2_bias,
                false,
                activation_code(d.v2_activation.activation),
            )?,
            v3_mul: MatMulLayer::new(h, &d.v3_mul, false)?,
            v3_bias: MatBiasLayer::new(h, &d.v3_bias, false, identity)?,
            sv3_mul: MatMulLayer::new(h, &d.sv3_mul, false)?,
            sv3_bias: MatBiasLayer::new(h, &d.sv3_bias, false, identity)?,
            v_ownership_conv: ConvLayer::new(h, m, &d.v_ownership_conv, l.fp16, l.nhwc, l.nhwc)?,
        })
    }

    /// KataGo `ValueHead::requiredWorkspaceBytes`.
    pub(crate) fn required_workspace_bytes(
        &self,
        h: &CudaHandles,
        batch_size: i32,
    ) -> Result<usize> {
        Ok(self
            .v1_conv
            .required_workspace_bytes(h, batch_size)?
            .max(4 * (batch_size * self.v1_channels * self.xy) as usize)
            .max(
                self.v_ownership_conv
                    .required_workspace_bytes(h, batch_size)?,
            )
            .max(4 * (batch_size * self.ownership_channels * self.xy) as usize))
    }

    /// KataGo `ValueHead::apply`.
    #[expect(clippy::too_many_arguments, reason = "KataGo's arguments")]
    pub(crate) fn apply(
        &self,
        h: &CudaHandles,
        scratch: &ScratchBuffers,
        batch_size: i32,
        masks: Masks,
        trunk: DevPtr,
        value: DevPtr,
        score_value: DevPtr,
        ownership: DevPtr,
        ws: Workspace,
    ) -> Result<()> {
        let (v1c, xy) = (self.v1_channels, self.xy);
        let v1_out = scratch.take(scratch.get_buf_size_xy(v1c))?;
        let v1_out2 = scratch.take(scratch.get_buf_size_xy(v1c))?;
        let v1_mean = scratch.take(scratch.get_buf_size_float(v1c * 3))?;
        let v2_out = scratch.take(scratch.get_buf_size_float(self.v2_channels))?;
        let ownership_scratch =
            scratch.take(scratch.get_buf_size_xy_float(self.ownership_channels))?;

        self.v1_conv
            .apply(h, batch_size, false, trunk, v1_out.buf(), ws.buf, ws.bytes)?;
        self.v1_bn
            .apply(h, batch_size, v1_out.buf(), masks.mask, v1_out2.buf())?;

        let (k, s) = (h.k(), h.s());
        let pooled = if self.layout.fp16 {
            hp::copy_from_half(k, s, v1_out2.buf(), ws.buf, batch_size * v1c * xy)?;
            ws.buf
        } else {
            v1_out2.buf()
        };
        if self.layout.nhwc {
            hp::value_head_pool_nhwc(
                k,
                s,
                pooled,
                v1_mean.buf(),
                batch_size,
                xy,
                v1c,
                masks.mask_sum,
            )?;
        } else {
            hp::value_head_pool_nchw(
                k,
                s,
                pooled,
                v1_mean.buf(),
                batch_size,
                v1c,
                xy,
                masks.mask_sum,
            )?;
        }
        self.v2_mul
            .apply(h, batch_size, v1_mean.buf(), v2_out.buf(), false)?;
        self.v2_bias.apply(h, batch_size, v2_out.buf())?;
        self.v3_mul
            .apply(h, batch_size, v2_out.buf(), value, false)?;
        self.v3_bias.apply(h, batch_size, value)?;
        self.sv3_mul
            .apply(h, batch_size, v2_out.buf(), score_value, false)?;
        self.sv3_bias.apply(h, batch_size, score_value)?;

        if self.layout.fp16 {
            self.v_ownership_conv.apply(
                h,
                batch_size,
                false,
                v1_out2.buf(),
                ownership_scratch.buf(),
                ws.buf,
                ws.bytes,
            )?;
            hp::copy_from_half(
                k,
                s,
                ownership_scratch.buf(),
                ownership,
                batch_size * self.ownership_channels * xy,
            )
        } else {
            self.v_ownership_conv.apply(
                h,
                batch_size,
                false,
                v1_out2.buf(),
                ownership,
                ws.buf,
                ws.bytes,
            )
        }
    }
}
