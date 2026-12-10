//! KataGo's MPSGraph net on the GPU: the graph built through MPSGraph, and running it.
//! `MPSGraphModelHandle` in KataGo 1.18.1 `metalbackend.swift`.

use std::ffi::c_void;
use std::ptr::NonNull;
use std::sync::Mutex;

use objc2::AnyThread;
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::ProtocolObject;
use objc2_foundation::{NSArray, NSData, NSDictionary, NSNumber};
use objc2_metal::{
    MTLBuffer, MTLCommandQueue, MTLCreateSystemDefaultDevice, MTLDevice, MTLResourceOptions,
};
use objc2_metal_performance_shaders::MPSDataType;
use objc2_metal_performance_shaders_graph::{
    MPSGraph, MPSGraphConvolution2DOpDescriptor, MPSGraphPaddingStyle, MPSGraphTensor,
    MPSGraphTensorData, MPSGraphTensorNamedDataLayout,
};

use super::{Binary, Input, Ops, Outputs, Reduce, Unary, build, policy_to_nhwc, to_nchw};
use crate::nn::backend::{Backend, BackendError, BatchPolicy, NetInput, NetOutput};
use crate::nn::desc::ModelDesc;

type Device = ProtocolObject<dyn MTLDevice>;
type Queue = ProtocolObject<dyn MTLCommandQueue>;
type MBuffer = ProtocolObject<dyn MTLBuffer>;
type Tensor = Retained<MPSGraphTensor>;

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

    fn constant(&mut self, data: &[f32], dims: &[usize]) -> Tensor {
        let bytes: Vec<u8> = data.iter().flat_map(|v| v.to_ne_bytes()).collect();
        let data = NSData::with_bytes(&bytes);
        // SAFETY: `data` holds the f32 values of `dims`.
        unsafe {
            self.graph
                .constantWithData_shape_dataType(&data, &ushape(dims), MPSDataType::Float32)
        }
    }

    fn scalar(&mut self, value: f64) -> Tensor {
        // SAFETY: a scalar constant.
        unsafe {
            self.graph
                .constantWithScalar_dataType(value, MPSDataType::Float32)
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
        // SAFETY: elementwise functions of an f32 tensor.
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
        // SAFETY: elementwise functions of two f32 tensors that broadcast.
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
        // SAFETY: a boolean predicate and two f32 tensors that broadcast.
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

    fn softmax(&mut self, x: &Tensor, axis: usize) -> Tensor {
        // SAFETY: an axis of the tensor.
        unsafe { self.graph.softMaxWithTensor_axis_name(x, i(axis), None) }
    }
}

/// The graph ready to run.
struct Built {
    device: Retained<Device>,
    queue: Retained<Queue>,
    graph: Retained<MPSGraph>,
    inputs: Vec<(Input, Tensor)>,
    outputs: Outputs<Tensor>,
}

// SAFETY: the device and queue may be used from any thread (Apple's "Metal Programming
// Guide"); the graph and its tensors are only used under `MpsGraph`'s lock.
unsafe impl Send for Built {}

/// KataGo's MPSGraph net on the default GPU, in f32. `MPSGraphModelHandle`.
pub(crate) struct MpsGraph {
    built: Mutex<Built>,
    device_name: String,
    nn_x: usize,
    nn_y: usize,
    in_c: usize,
    global_c: usize,
    meta_c: usize,
    policy_c: usize,
    score_c: usize,
}

impl MpsGraph {
    /// Builds the graph of `desc` for `nn_x × nn_y` boards on the default GPU.
    ///
    /// # Errors
    ///
    /// There is no Metal device, or the net has a layer KataGo's Metal backend refuses.
    pub(crate) fn new(desc: &ModelDesc, nn_x: usize, nn_y: usize) -> Result<Self, String> {
        autoreleasepool(|_| {
            let device = MTLCreateSystemDefaultDevice().ok_or("no Metal device")?;
            let queue = device.newCommandQueue().ok_or("no Metal command queue")?;
            // SAFETY: a new, empty graph.
            let graph = unsafe { MPSGraph::new() };
            let mut g = Graph {
                graph,
                inputs: Vec::new(),
            };
            let outputs = build(&mut g, desc, nn_x, nn_y)?;
            let n = |c: i32| usize::try_from(c).unwrap_or(0);
            Ok(Self {
                device_name: device.name().to_string(),
                built: Mutex::new(Built {
                    device,
                    queue,
                    graph: g.graph,
                    inputs: g.inputs,
                    outputs,
                }),
                nn_x,
                nn_y,
                in_c: n(desc.num_input_channels),
                global_c: n(desc.num_input_global_channels),
                meta_c: n(desc.num_input_meta_channels),
                policy_c: n(desc.num_policy_channels),
                score_c: n(desc.num_score_value_channels),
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

/// The first `n` values of a shared buffer.
fn read(buf: &MBuffer, n: usize) -> Vec<f32> {
    let p: NonNull<c_void> = buf.contents();
    // SAFETY: the buffer is shared, holds `n` f32s, and the GPU is done with it.
    unsafe { std::slice::from_raw_parts(p.as_ptr().cast::<f32>(), n).to_vec() }
}

impl Backend for MpsGraph {
    fn name(&self) -> &'static str {
        "Metal"
    }

    fn device(&self) -> String {
        format!("MPSGraph, GPU {}", self.device_name)
    }

    fn batch_policy(&self) -> BatchPolicy {
        BatchPolicy::Dynamic
    }

    /// `MPSGraphModelHandle.apply`: the inputs in NCHW, the graph run on the queue, and the
    /// outputs read back; the policy goes back to NHWC.
    fn apply(&self, input: &NetInput<'_>) -> Result<NetOutput, BackendError> {
        let b = input.batch;
        let hw = self.nn_x * self.nn_y;
        if input.x_len != self.nn_x || input.y_len != self.nn_y {
            return Err(BackendError(format!(
                "the MPSGraph net was built for {}x{}, not {}x{}",
                self.nn_x, self.nn_y, input.x_len, input.y_len
            )));
        }
        let built = self
            .built
            .lock()
            .map_err(|_| BackendError("the MPSGraph lock was poisoned".into()))?;
        autoreleasepool(|_| {
            let (nchw, mask) = to_nchw(input.spatial, b, self.in_c, hw);
            let dev = &*built.device;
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
                let buf = buffer(dev, &data[..len.min(data.len())], len)?;
                keys.push(&**t);
                feeds.push(tensor_data(&buf, &dims));
            }
            let feeds = NSDictionary::from_retained_objects(&keys, &feeds);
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
                let buf = buffer(dev, &[], len)?;
                results.push(tensor_data(&buf, dims));
                bufs.push((buf, len));
            }
            let out_keys: Vec<&MPSGraphTensor> = outs.iter().map(|(t, _)| &***t).collect();
            let results = NSDictionary::from_retained_objects(&out_keys, &results);
            // SAFETY: every placeholder is fed and every output has a buffer of its shape;
            // the call returns when the GPU is done.
            unsafe {
                built
                    .graph
                    .runWithMTLCommandQueue_feeds_targetOperations_resultsDictionary(
                        &built.queue,
                        &feeds,
                        None,
                        &results,
                    );
            }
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
}
