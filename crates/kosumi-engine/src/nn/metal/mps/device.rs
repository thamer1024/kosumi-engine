//! KataGo's MPSGraph net on the GPU: the graph built through MPSGraph, and running it.
//! `MPSGraphModelHandle` in KataGo 1.19.0 `metalbackend.swift`.

use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::{Arc, Mutex};

use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::{NSObjectProtocol, ProtocolObject};
use objc2::{AnyThread, sel};
use objc2_foundation::{NSArray, NSData, NSDictionary, NSNumber};
use objc2_metal::{
    MTLBuffer, MTLCommandBuffer, MTLCommandQueue, MTLCreateSystemDefaultDevice, MTLDevice,
    MTLResourceOptions,
};
use objc2_metal_performance_shaders::{MPSCommandBuffer, MPSDataType};
use objc2_metal_performance_shaders_graph::{
    MPSGraph, MPSGraphCompilationDescriptor, MPSGraphConvolution2DOpDescriptor,
    MPSGraphExecutionDescriptor, MPSGraphOptimization, MPSGraphPaddingStyle, MPSGraphTensor,
    MPSGraphTensorData, MPSGraphTensorNamedDataLayout,
};

use super::limits::BatchLimits;
use super::pad::PaddedHandle;
use super::{
    Binary, Float, Input, Ops, Outputs, PadBatch, Reduce, Unary, build, policy_to_nhwc, to_nchw,
};
use crate::nn::backend::{
    BackendError, BatchPolicy, ComputeContext, ComputeHandle, HandleParams, ModelHeader, NetInput,
    NetOutput,
};
use crate::nn::desc::ModelDesc;

type Device = ProtocolObject<dyn MTLDevice>;
type Queue = ProtocolObject<dyn MTLCommandQueue>;
type MBuffer = ProtocolObject<dyn MTLBuffer>;
type Tensor = Retained<MPSGraphTensor>;
type TensorMap = NSDictionary<MPSGraphTensor, MPSGraphTensorData>;
/// The buffers of a batch's outputs with their lengths, in the order of `NetOutput`.
type OutputBuffers = Vec<(Retained<MBuffer>, usize)>;

/// A shape as MPSGraph takes it.
fn shape(dims: &[isize]) -> Retained<NSArray<NSNumber>> {
    let nums: Vec<_> = dims.iter().map(|&d| NSNumber::new_isize(d)).collect();
    NSArray::from_retained_slice(&nums)
}

fn ushape(dims: &[usize]) -> Retained<NSArray<NSNumber>> {
    let nums: Vec<_> = dims.iter().map(|&d| NSNumber::new_usize(d)).collect();
    NSArray::from_retained_slice(&nums)
}

/// Converts an axis or a count to MPSGraph's signed integer.
fn i(v: usize) -> isize {
    isize::try_from(v).unwrap_or(isize::MAX)
}

/// MPSGraph's name for a type.
fn data_type(float: Float) -> MPSDataType {
    match float {
        Float::F32 => MPSDataType::Float32,
        Float::F16 => MPSDataType::Float16,
    }
}

/// How the graph is compiled when it first runs. The default optimization level, level 1, may move
/// parts of an f16 graph to the Neural Engine, which on some Macs made the outputs much less
/// accurate and slower, so level 0 keeps the whole graph on the GPU. Returns whether this system
/// takes the level: calling a method that an older one lacks would end the process.
fn execution_descriptor() -> (Retained<MPSGraphExecutionDescriptor>, bool) {
    // SAFETY: new descriptors, and properties of them.
    unsafe {
        let compilation = MPSGraphCompilationDescriptor::new();
        let execution = MPSGraphExecutionDescriptor::new();
        let takes_level = execution.respondsToSelector(sel!(setCompilationDescriptor:))
            && compilation.respondsToSelector(sel!(setOptimizationLevel:));
        if takes_level {
            compilation.setOptimizationLevel(MPSGraphOptimization::Level0);
            execution.setCompilationDescriptor(Some(&compilation));
        }
        (execution, takes_level)
    }
}

/// The graph being built, and its placeholders.
struct Graph {
    graph: Retained<MPSGraph>,
    inputs: Vec<(Input, Tensor)>,
}

// The calls below are MPSGraph's, on tensors of this graph with the types and shapes
// `metallayers.swift` gives them; none takes a pointer from us but `NSData`'s copy.
impl Ops for Graph {
    type T = Tensor;

    fn input(&mut self, which: Input, dims: &[isize]) -> Tensor {
        // SAFETY: a placeholder of a shape and f32.
        let t = unsafe {
            self.graph.placeholderWithShape_dataType_name(
                Some(&shape(dims)),
                MPSDataType::Float32,
                None,
            )
        };
        self.inputs.push((which, t.clone()));
        t
    }

    fn float(&self, x: &Tensor) -> Float {
        // SAFETY: a property of the tensor.
        if unsafe { x.dataType() } == MPSDataType::Float16 {
            Float::F16
        } else {
            Float::F32
        }
    }

    fn cast(&mut self, x: &Tensor, to: Float) -> Tensor {
        // SAFETY: a tensor of floats to another type of floats.
        unsafe { self.graph.castTensor_toType_name(x, data_type(to), None) }
    }

    fn constant(&mut self, data: &[f32], dims: &[usize], float: Float) -> Tensor {
        let bytes: Vec<u8> = match float {
            Float::F32 => data.iter().flat_map(|v| v.to_ne_bytes()).collect(),
            Float::F16 => data
                .iter()
                .flat_map(|&v| half::f16::from_f32(v).to_ne_bytes())
                .collect(),
        };
        let data = NSData::with_bytes(&bytes);
        // SAFETY: `data` holds the values of `dims` in `float`.
        unsafe {
            self.graph
                .constantWithData_shape_dataType(&data, &ushape(dims), data_type(float))
        }
    }

    fn scalar(&mut self, value: f64, float: Float) -> Tensor {
        // SAFETY: a scalar constant.
        unsafe {
            self.graph
                .constantWithScalar_dataType(value, data_type(float))
        }
    }

    fn conv2d(&mut self, x: &Tensor, w: &Tensor) -> Tensor {
        // SAFETY: `ConvLayer`'s descriptor: stride 1, no dilation, TF_SAME, NCHW and OIHW.
        unsafe {
            let d = MPSGraphConvolution2DOpDescriptor::descriptorWithStrideInX_strideInY_dilationRateInX_dilationRateInY_groups_paddingStyle_dataLayout_weightsLayout(
                1,
                1,
                1,
                1,
                1,
                MPSGraphPaddingStyle::TF_SAME,
                MPSGraphTensorNamedDataLayout::NCHW,
                MPSGraphTensorNamedDataLayout::OIHW,
            )
            .expect("a valid convolution descriptor");
            self.graph
                .convolution2DWithSourceTensor_weightsTensor_descriptor_name(x, w, &d, None)
        }
    }

    fn unary(&mut self, op: Unary, x: &Tensor) -> Tensor {
        let g = &self.graph;
        // SAFETY: elementwise functions of a tensor of floats.
        unsafe {
            match op {
                Unary::Relu => g.reLUWithTensor_name(x, None),
                Unary::Sigmoid => g.sigmoidWithTensor_name(x, None),
                Unary::Square => g.squareWithTensor_name(x, None),
                Unary::Sqrt => g.squareRootWithTensor_name(x, None),
                Unary::Exp => g.exponentWithTensor_name(x, None),
                Unary::Log => g.logarithmWithTensor_name(x, None),
                Unary::Tanh => g.tanhWithTensor_name(x, None),
            }
        }
    }

    fn binary(&mut self, op: Binary, a: &Tensor, b: &Tensor) -> Tensor {
        let g = &self.graph;
        // SAFETY: elementwise functions of two tensors of one type that broadcast.
        unsafe {
            match op {
                Binary::Add => g.additionWithPrimaryTensor_secondaryTensor_name(a, b, None),
                Binary::Sub => g.subtractionWithPrimaryTensor_secondaryTensor_name(a, b, None),
                Binary::Mul => g.multiplicationWithPrimaryTensor_secondaryTensor_name(a, b, None),
                Binary::Div => g.divisionWithPrimaryTensor_secondaryTensor_name(a, b, None),
                Binary::Min => g.minimumWithPrimaryTensor_secondaryTensor_name(a, b, None),
            }
        }
    }

    fn less(&mut self, a: &Tensor, b: &Tensor) -> Tensor {
        // SAFETY: as `binary`.
        unsafe {
            self.graph
                .lessThanWithPrimaryTensor_secondaryTensor_name(a, b, None)
        }
    }

    fn select(&mut self, p: &Tensor, t: &Tensor, f: &Tensor) -> Tensor {
        // SAFETY: a boolean predicate and two tensors of one type that broadcast.
        unsafe {
            self.graph
                .selectWithPredicateTensor_truePredicateTensor_falsePredicateTensor_name(
                    p, t, f, None,
                )
        }
    }

    fn matmul(&mut self, a: &Tensor, b: &Tensor) -> Tensor {
        // SAFETY: matrices whose inner sizes agree.
        unsafe {
            self.graph
                .matrixMultiplicationWithPrimaryTensor_secondaryTensor_name(a, b, None)
        }
    }

    fn reshape(&mut self, x: &Tensor, dims: &[isize]) -> Tensor {
        // SAFETY: a shape of as many values.
        unsafe {
            self.graph
                .reshapeTensor_withShape_name(x, &shape(dims), None)
        }
    }

    fn transpose(&mut self, x: &Tensor, perm: &[usize]) -> Tensor {
        // SAFETY: a permutation of the tensor's axes.
        unsafe {
            self.graph
                .transposeTensor_permutation_name(x, &ushape(perm), None)
        }
    }

    fn reduce(&mut self, op: Reduce, x: &Tensor, axes: &[usize]) -> Tensor {
        let axes = ushape(axes);
        // SAFETY: axes of the tensor.
        unsafe {
            match op {
                Reduce::Sum => self
                    .graph
                    .reductionSumWithTensor_axes_name(x, Some(&axes), None),
                Reduce::Max => {
                    self.graph
                        .reductionMaximumWithTensor_axes_name(x, Some(&axes), None)
                }
            }
        }
    }

    fn concat(&mut self, xs: &[Tensor], axis: usize) -> Tensor {
        let xs = NSArray::from_retained_slice(xs);
        // SAFETY: tensors of the same shape but on `axis`.
        unsafe { self.graph.concatTensors_dimension_name(&xs, i(axis), None) }
    }

    fn slice(&mut self, x: &Tensor, axis: usize, start: usize, len: usize) -> Tensor {
        // SAFETY: a range within the axis.
        unsafe {
            self.graph
                .sliceTensor_dimension_start_length_name(x, axis, i(start), i(len), None)
        }
    }

    fn split(&mut self, x: &Tensor, sizes: &[usize], axis: usize) -> Vec<Tensor> {
        // SAFETY: sizes that add up to the axis.
        unsafe {
            self.graph
                .splitTensor_splitSizes_axis_name(x, &ushape(sizes), i(axis), None)
        }
        .to_vec()
    }

    fn reverse(&mut self, x: &Tensor, axis: usize) -> Tensor {
        // SAFETY: an axis of the tensor.
        unsafe {
            self.graph
                .reverseTensor_axes_name(x, &ushape(&[axis]), None)
        }
    }

    fn softmax(&mut self, x: &Tensor, axis: usize) -> Tensor {
        // SAFETY: an axis of the tensor.
        unsafe { self.graph.softMaxWithTensor_axis_name(x, i(axis), None) }
    }
}

/// The graph ready to run.
struct Built {
    device: Retained<Device>,
    graph: Retained<MPSGraph>,
    inputs: Vec<(Input, Tensor)>,
    outputs: Outputs<Tensor>,
    execution: Retained<MPSGraphExecutionDescriptor>,
}

// SAFETY: the device may be used from any thread (Apple's "Metal Programming
// Guide"); the graph and its tensors are only used under `MpsGraph`'s lock.
unsafe impl Send for Built {}

/// KataGo's MPSGraph net on the default GPU. `MPSGraphModelHandle`.
pub(crate) struct MpsGraph {
    built: Mutex<Built>,
    header: ModelHeader,
    device_name: String,
    nn_x: usize,
    nn_y: usize,
    in_c: usize,
    global_c: usize,
    meta_c: usize,
    policy_c: usize,
    score_c: usize,
    /// Whether every batch runs at the max batch size (KataGo 1.19.0 `metalPadBatch`).
    pad: PadBatch,
    /// What the trunk is computed in.
    float: Float,
    /// Built without the mask's work, for boards that all fill the net.
    exact: bool,
    limits: BatchLimits,
}

impl MpsGraph {
    /// Builds the graph of `desc` for `nn_x × nn_y` boards on the default GPU, whose batches
    /// run padded to the max batch size if `pad` says so, with its trunk in `float`, or in f32 on
    /// a system too old for f16, and without the mask's work if `exact` (every board fills the
    /// net).
    ///
    /// # Errors
    ///
    /// There is no Metal device, or the net has a layer KataGo's Metal backend refuses.
    pub(crate) fn new(
        desc: &ModelDesc,
        nn_x: usize,
        nn_y: usize,
        pad: PadBatch,
        (float, exact): (Float, bool),
    ) -> Result<Self, String> {
        autoreleasepool(|_| {
            let device = MTLCreateSystemDefaultDevice().ok_or("no Metal device")?;
            // SAFETY: a new, empty graph.
            let graph = unsafe { MPSGraph::new() };
            let mut g = Graph {
                graph,
                inputs: Vec::new(),
            };
            let (execution, on_gpu_only) = execution_descriptor();
            // f16 only where it is sure to stay on the GPU (DIFFERENCES.md).
            let float = if on_gpu_only { float } else { Float::F32 };
            let outputs = build(&mut g, desc, nn_x, nn_y, float, exact)?;
            let n = |c: i32| usize::try_from(c).unwrap_or(0);
            Ok(Self {
                device_name: device.name().to_string(),
                header: desc.into(),
                built: Mutex::new(Built {
                    device,
                    graph: g.graph,
                    inputs: g.inputs,
                    outputs,
                    execution,
                }),
                nn_x,
                nn_y,
                in_c: n(desc.num_input_channels),
                global_c: n(desc.num_input_global_channels),
                meta_c: n(desc.num_input_meta_channels),
                policy_c: n(desc.num_policy_channels),
                score_c: n(desc.num_score_value_channels),
                pad,
                float,
                exact,
                limits: BatchLimits::new(desc, nn_x, nn_y),
            })
        })
    }
}

/// A shared buffer holding `data`, or of `len` zeros.
fn buffer(device: &Device, data: &[f32], len: usize) -> Result<Retained<MBuffer>, BackendError> {
    let bytes = 4 * len.max(data.len()).max(1);
    let b = device
        .newBufferWithLength_options(bytes, MTLResourceOptions::StorageModeShared)
        .ok_or_else(|| BackendError(format!("Metal could not allocate {bytes} bytes")))?;
    // SAFETY: the buffer is shared and holds at least `data.len()` f32s.
    unsafe {
        std::ptr::copy_nonoverlapping(
            data.as_ptr(),
            b.contents().as_ptr().cast::<f32>(),
            data.len(),
        );
    }
    Ok(b)
}

/// The tensor data of `buf` as `dims`, f32.
fn tensor_data(buf: &MBuffer, dims: &[usize]) -> Retained<MPSGraphTensorData> {
    // SAFETY: `buf` holds the f32 values of `dims`.
    unsafe {
        MPSGraphTensorData::initWithMTLBuffer_shape_dataType(
            MPSGraphTensorData::alloc(),
            buf,
            &ushape(dims),
            MPSDataType::Float32,
        )
    }
}

/// Encodes the graph on `feeds`, into the buffers of `results`, on a command buffer of `queue`,
/// and commits it; the caller waits for it with [`finish`], with the graph's lock released.
fn encode(
    built: &Built,
    queue: &Queue,
    feeds: &TensorMap,
    results: &TensorMap,
) -> Retained<ProtocolObject<dyn MTLCommandBuffer>> {
    // SAFETY: every placeholder is fed and every output has a buffer of its shape, which live
    // until the GPU is done.
    unsafe {
        let buffer = MPSCommandBuffer::commandBufferFromCommandQueue(queue);
        built
            .graph
            .encodeToCommandBuffer_feeds_targetOperations_resultsDictionary_executionDescriptor(
                &buffer,
                feeds,
                None,
                results,
                Some(&built.execution),
            );
        buffer.commit();
        // `MPSCommandBuffer` forwards the rest of `MTLCommandBuffer` to the command buffer it
        // wraps, which objc2's checks of debug builds take for a missing method; so they are
        // sent to that command buffer, as the forwarding does.
        buffer.commandBuffer()
    }
}

/// Waits for `committed`.
///
/// # Errors
///
/// The GPU reports one, for which KataGo ends the process.
fn finish(committed: &ProtocolObject<dyn MTLCommandBuffer>) -> Result<(), BackendError> {
    committed.waitUntilCompleted();
    match committed.error() {
        Some(e) => Err(BackendError(format!("Metal GPU error: {e}"))),
        None => Ok(()),
    }
}

/// The first `n` values of a shared buffer.
fn read(buf: &MBuffer, n: usize) -> Vec<f32> {
    let p: NonNull<c_void> = buf.contents();
    // SAFETY: the buffer is shared, holds `n` f32s, and the GPU is done with it.
    unsafe { std::slice::from_raw_parts(p.as_ptr().cast::<f32>(), n).to_vec() }
}

impl ComputeContext for MpsGraph {
    fn name(&self) -> &'static str {
        "Metal"
    }

    fn device(&self) -> String {
        let float = match self.float {
            Float::F32 => "FP32",
            Float::F16 => "FP16",
        };
        let exact = if self.exact { " (mask optimized)" } else { "" };
        format!("MPSGraph, GPU {}{exact} ({float})", self.device_name)
    }

    fn batch_policy(&self) -> BatchPolicy {
        self.pad.batch_policy()
    }

    fn default_server_threads(&self) -> usize {
        default_server_threads(cfg!(target_os = "macos"))
    }

    fn model_header(&self) -> &ModelHeader {
        &self.header
    }

    /// KataGo 1.19.0 `MetalProcess::getMetalOutput`: with `metalPadBatch`, every batch runs at
    /// the max batch size.
    fn create_handle(
        self: Arc<Self>,
        params: &HandleParams,
    ) -> Result<Box<dyn ComputeHandle>, BackendError> {
        self.limits.check(params.max_batch_size)?;
        let (pad, fp16) = (self.pad, self.float == Float::F16);
        let queue = self
            .built
            .lock()
            .map_err(|_| BackendError("the MPSGraph lock was poisoned".into()))?
            .device
            .newCommandQueue()
            .ok_or_else(|| BackendError("no Metal command queue".into()))?;
        let handle: Box<dyn ComputeHandle> = Box::new(MpsHandle {
            net: self,
            queue,
            fp16,
        });
        match pad {
            PadBatch::Fixed => Ok(Box::new(PaddedHandle::new(handle, params.max_batch_size))),
            PadBatch::Dynamic => Ok(handle),
        }
    }
}

/// The server threads by default: two on a Mac, where KataGo's default is one. On an M5, one
/// thread's small batches left the GPU at its lowest clock in some runs (b10c128 at 1943 and
/// 505 visits per second), two ran steadily (2935 and 3024) and a transformer about 7% faster,
/// for about 185 MB more with tf2 (measured 2026-12-21). One on an iPad or iPhone,
/// until it is measured there.
fn default_server_threads(macos: bool) -> usize {
    if macos { 2 } else { 1 }
}

/// One server thread's handle on the shared graph, with a command queue of its own, so that the
/// GPU runs the server threads' batches at once, as each of KataGo's `MPSGraphModelHandle`s has
/// its own queue (and graph). The graph is locked only while a batch is encoded: held while the
/// GPU ran too, two server threads ran one batch at a time, and b10c128 on an M5 Mac at 324
/// visits per second with 4 search threads where it now runs at 2947 and KataGo at 609
/// (measured 2026-12-21).
struct MpsHandle {
    net: Arc<MpsGraph>,
    queue: Retained<Queue>,
    fp16: bool,
}

// SAFETY: a command queue may be used from any thread (Apple's "Metal Programming Guide"); the
// graph is used under `MpsGraph`'s lock.
unsafe impl Send for MpsHandle {}

impl ComputeHandle for MpsHandle {
    fn is_using_fp16(&self) -> bool {
        self.fp16
    }

    fn get_output(&mut self, input: &NetInput<'_>) -> Result<NetOutput, BackendError> {
        self.net.apply(&self.queue, input)
    }
}

impl MpsGraph {
    /// `MPSGraphModelHandle.apply`: the inputs in NCHW, the graph run on `queue`, and the
    /// outputs read back; the policy goes back to NHWC.
    fn apply(&self, queue: &Queue, input: &NetInput<'_>) -> Result<NetOutput, BackendError> {
        let b = input.batch;
        let hw = self.nn_x * self.nn_y;
        if input.x_len != self.nn_x || input.y_len != self.nn_y {
            return Err(BackendError(format!(
                "the MPSGraph net was built for {}x{}, not {}x{}",
                self.nn_x, self.nn_y, input.x_len, input.y_len
            )));
        }
        autoreleasepool(|_| {
            let built = self
                .built
                .lock()
                .map_err(|_| BackendError("the MPSGraph lock was poisoned".into()))?;
            let feeds = self.feeds(&built, input)?;
            let (results, bufs) = self.results(&built, b)?;
            let committed = encode(&built, queue, &feeds, &results);
            // Released before the GPU is waited for, so that another server thread can encode.
            drop(built);
            finish(&committed)?;
            let pc = self.policy_c;
            let mut v = bufs.iter().map(|(buf, len)| read(buf, *len));
            let mut next = || v.next().unwrap_or_default();
            let policy = policy_to_nhwc(&next(), b, pc, hw);
            Ok(NetOutput {
                policy,
                policy_pass: next(),
                value: next(),
                score_value: next(),
                ownership: next(),
            })
        })
    }

    /// The inputs of `input` in shared buffers, by placeholder, the spatial ones in NCHW.
    ///
    /// # Errors
    ///
    /// A buffer could not be allocated.
    fn feeds(
        &self,
        built: &Built,
        input: &NetInput<'_>,
    ) -> Result<Retained<TensorMap>, BackendError> {
        let b = input.batch;
        let hw = self.nn_x * self.nn_y;
        let (nchw, mask) = to_nchw(input.spatial, b, self.in_c, hw);
        if self.exact {
            super::check_full_boards(&mask)?;
        }
        let mut keys = Vec::new();
        let mut feeds = Vec::new();
        for (which, t) in &built.inputs {
            let (data, dims): (&[f32], Vec<usize>) = match which {
                Input::Spatial => (&nchw, vec![b, self.in_c, self.nn_y, self.nn_x]),
                Input::Global => (input.global, vec![b, self.global_c, 1, 1]),
                Input::Meta => (input.meta.unwrap_or(&[]), vec![b, self.meta_c, 1, 1]),
                Input::Mask => (&mask, vec![b, 1, self.nn_y, self.nn_x]),
            };
            let len: usize = dims.iter().product();
            let buf = buffer(&built.device, &data[..len.min(data.len())], len)?;
            keys.push(&**t);
            feeds.push(tensor_data(&buf, &dims));
        }
        Ok(NSDictionary::from_retained_objects(&keys, &feeds))
    }

    /// Shared buffers for the outputs of a batch of `b`, by output, and the buffers with their
    /// lengths in the order of `NetOutput`.
    ///
    /// # Errors
    ///
    /// A buffer could not be allocated.
    fn results(
        &self,
        built: &Built,
        b: usize,
    ) -> Result<(Retained<TensorMap>, OutputBuffers), BackendError> {
        let (pc, sc) = (self.policy_c, self.score_c);
        let o = &built.outputs;
        let outs = [
            (&o.policy, vec![b, pc, self.nn_y, self.nn_x]),
            (&o.pass, vec![b, pc]),
            (&o.value, vec![b, 3]),
            (&o.score, vec![b, sc]),
            (&o.ownership, vec![b, 1, self.nn_y, self.nn_x]),
        ];
        let mut bufs = Vec::new();
        let mut results = Vec::new();
        for (_, dims) in &outs {
            let len: usize = dims.iter().product();
            let buf = buffer(&built.device, &[], len)?;
            results.push(tensor_data(&buf, dims));
            bufs.push((buf, len));
        }
        let keys: Vec<&MPSGraphTensor> = outs.iter().map(|(t, _)| &***t).collect();
        Ok((NSDictionary::from_retained_objects(&keys, &results), bufs))
    }
}
