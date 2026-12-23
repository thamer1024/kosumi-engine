//! Running a compiled Core ML model on the Neural Engine. KataGo 1.19.0
//! `cpp/neuralnet/metalbackend.swift` `CoreMLComputeHandle` and `createCoreMLComputeHandle`.

use std::cell::RefCell;
use std::ffi::c_void;
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::sync::Arc;

use block2::StackBlock;
use half::f16;
use objc2::AnyThread;
use objc2::rc::{Retained, autoreleasepool};
use objc2::runtime::{AnyObject, ProtocolObject};
use objc2_core_ml::{
    MLComputeUnits, MLDictionaryFeatureProvider, MLFeatureProvider, MLFeatureValue, MLModel,
    MLModelConfiguration, MLMultiArray, MLMultiArrayDataType,
};
use objc2_foundation::{NSArray, NSDictionary, NSError, NSInteger, NSNumber, NSString, NSURL};

use super::super::mps::{check_full_boards, policy_to_nhwc, to_nchw};
use super::{dense, io_names};
use crate::nn::backend::{
    BackendError, BatchPolicy, ComputeContext, ComputeHandle, HandleParams, ModelHeader, NetInput,
    NetOutput,
};
use crate::nn::net_header::NetHeader;

/// The channels of the value output: win, loss and no result.
const VALUE_CHANNELS: usize = 3;

/// The server threads by default: on an M5 Mac two gave b10c128 about 27% more visits per
/// second than one, as KataGo's two Neural Engine threads did, without more memory
/// (measured 2026-12-20).
const SERVER_THREADS: usize = 2;

/// The sizes of the net's inputs and outputs.
#[derive(Debug, Clone, Copy)]
struct Dims {
    nn_x: usize,
    nn_y: usize,
    spatial: usize,
    global: usize,
    meta: usize,
    policy: usize,
    score_value: usize,
}

/// A compiled Core ML model; each server thread loads its own, as KataGo's Neural Engine
/// threads each load theirs.
pub(crate) struct CoreMlNet {
    path: PathBuf,
    header: ModelHeader,
    dims: Dims,
    /// The model was converted without the mask's work, for boards that all fill the net.
    without_mask: bool,
}

impl CoreMlNet {
    /// The compiled model at `path` for the model of `header` at `nn_x × nn_y`, loaded once to see that it
    /// loads.
    ///
    /// # Errors
    ///
    /// The model is not there or Core ML could not load it.
    pub(crate) fn open(
        header: &NetHeader,
        (nn_x, nn_y): (usize, usize),
        path: PathBuf,
        without_mask: bool,
    ) -> Result<Self, String> {
        if !path.exists() {
            return Err(format!("no compiled Core ML model at {}", path.display()));
        }
        load(&path)?;
        let dims = Dims {
            nn_x,
            nn_y,
            spatial: header.num_input_channels,
            global: header.num_input_global_channels,
            meta: header.model.num_input_meta_channels,
            policy: header.model.num_policy_channels,
            score_value: header.num_score_value_channels,
        };
        Ok(Self {
            path,
            header: header.model.clone(),
            dims,
            without_mask,
        })
    }
}

/// Core ML's message for `e`.
fn ns_error(e: &NSError) -> String {
    e.localizedDescription().to_string()
}

/// Loads the compiled model at `path` for the CPU and the Neural Engine, without the GPU.
/// `createCoreMLComputeHandle`.
fn load(path: &Path) -> Result<Retained<MLModel>, String> {
    let url = NSURL::from_file_path(path)
        .ok_or_else(|| format!("not a file path: {}", path.display()))?;
    autoreleasepool(|_| {
        // SAFETY: a configuration made here, and a URL of a file path.
        let model = unsafe {
            let config = MLModelConfiguration::new();
            config.setComputeUnits(MLComputeUnits::CPUAndNeuralEngine);
            MLModel::modelWithContentsOfURL_configuration_error(&url, &config)
        };
        model.map_err(|e| {
            format!(
                "Core ML could not load {}: {}",
                path.display(),
                ns_error(&e)
            )
        })
    })
}

impl ComputeContext for CoreMlNet {
    fn name(&self) -> &'static str {
        "Core ML"
    }

    fn device(&self) -> String {
        format!("Apple Neural Engine (Core ML, {})", self.path.display())
    }

    fn batch_policy(&self) -> BatchPolicy {
        BatchPolicy::Dynamic
    }

    fn default_server_threads(&self) -> usize {
        SERVER_THREADS
    }

    fn model_header(&self) -> &ModelHeader {
        &self.header
    }

    fn create_handle(
        self: Arc<Self>,
        _params: &HandleParams,
    ) -> Result<Box<dyn ComputeHandle>, BackendError> {
        let model = load(&self.path).map_err(BackendError)?;
        let inputs = Inputs::new(self.dims).map_err(BackendError)?;
        Ok(Box::new(CoreMlHandle {
            model,
            inputs,
            outputs: OutputNames::new(),
            dims: self.dims,
            without_mask: self.without_mask,
        }))
    }
}

/// One position's inputs, kept for every prediction of a server thread. Not in KataGo, which
/// makes the arrays, their names and the provider again for each position
/// (`CoreMLComputeHandle.runSingleInference`): here a position is copied into the same arrays,
/// which Core ML reads during the prediction.
struct Inputs {
    /// Reads the arrays below by pointer, so it is declared, and dropped, before them.
    provider: Retained<MLDictionaryFeatureProvider>,
    spatial: Box<[f32]>,
    global: Box<[f32]>,
    mask: Box<[f32]>,
    /// For a model with a metadata encoder.
    meta: Option<Box<[f32]>>,
}

impl Inputs {
    fn new(d: Dims) -> Result<Self, String> {
        let hw = d.nn_x * d.nn_y;
        let spatial = vec![0.0f32; d.spatial * hw].into_boxed_slice();
        let global = vec![0.0f32; d.global].into_boxed_slice();
        let mask = vec![0.0f32; hw].into_boxed_slice();
        let meta = (d.meta > 0).then(|| vec![0.0f32; d.meta].into_boxed_slice());
        let mut arrays = vec![
            (
                io_names::SPATIAL,
                wrap(&spatial, &[1, d.spatial, d.nn_y, d.nn_x])?,
            ),
            (io_names::GLOBAL, wrap(&global, &[1, d.global])?),
            (io_names::MASK, wrap(&mask, &[1, 1, d.nn_y, d.nn_x])?),
        ];
        if let Some(meta) = &meta {
            arrays.push((io_names::META, wrap(meta, &[1, d.meta])?));
        }
        Ok(Self {
            provider: features(&arrays)?,
            spatial,
            global,
            mask,
            meta,
        })
    }

    /// Copies a position in.
    ///
    /// # Errors
    ///
    /// The position has no metadata for a model that reads it, or the reverse.
    fn set(&mut self, row: &Row<'_>) -> Result<(), String> {
        self.spatial.copy_from_slice(row.spatial);
        self.global.copy_from_slice(row.global);
        self.mask.copy_from_slice(row.mask);
        match (&mut self.meta, row.meta) {
            (Some(to), Some(from)) => to.copy_from_slice(from),
            (None, _) => {}
            (Some(_), None) => {
                return Err("the Core ML model reads metadata the position does not have".into());
            }
        }
        Ok(())
    }
}

/// The outputs' names as Core ML takes them, made once for a server thread.
struct OutputNames {
    policy: Retained<NSString>,
    policy_pass: Retained<NSString>,
    value: Retained<NSString>,
    score_value: Retained<NSString>,
    ownership: Retained<NSString>,
}

impl OutputNames {
    fn new() -> Self {
        Self {
            policy: NSString::from_str(io_names::POLICY),
            policy_pass: NSString::from_str(io_names::POLICY_PASS),
            value: NSString::from_str(io_names::VALUE),
            score_value: NSString::from_str(io_names::SCORE_VALUE),
            ownership: NSString::from_str(io_names::OWNERSHIP),
        }
    }
}

/// One server thread's own model.
struct CoreMlHandle {
    model: Retained<MLModel>,
    inputs: Inputs,
    outputs: OutputNames,
    dims: Dims,
    without_mask: bool,
}

impl ComputeHandle for CoreMlHandle {
    fn is_using_fp16(&self) -> bool {
        true
    }

    /// `CoreMLComputeHandle.apply`, one prediction for each position. KataGo makes them at
    /// once on Grand Central Dispatch; here they run in turn, and server threads run at once.
    fn get_output(&mut self, input: &NetInput<'_>) -> Result<NetOutput, BackendError> {
        let d = self.dims;
        if input.x_len != d.nn_x || input.y_len != d.nn_y {
            return Err(BackendError(format!(
                "the Core ML model was converted for {}x{}, not {}x{}",
                d.nn_x, d.nn_y, input.x_len, input.y_len
            )));
        }
        let hw = d.nn_x * d.nn_y;
        let (spatial, mask) = to_nchw(input.spatial, input.batch, d.spatial, hw);
        if self.without_mask {
            check_full_boards(&mask)?;
        }
        let mut out = NetOutput {
            policy: Vec::with_capacity(input.batch * hw * d.policy),
            policy_pass: Vec::with_capacity(input.batch * d.policy),
            value: Vec::with_capacity(input.batch * VALUE_CHANNELS),
            score_value: Vec::with_capacity(input.batch * d.score_value),
            ownership: Vec::with_capacity(input.batch * hw),
        };
        for b in 0..input.batch {
            let row = Row {
                spatial: &spatial[b * d.spatial * hw..(b + 1) * d.spatial * hw],
                global: &input.global[b * d.global..(b + 1) * d.global],
                mask: &mask[b * hw..(b + 1) * hw],
                meta: input.meta.map(|m| &m[b * d.meta..(b + 1) * d.meta]),
            };
            self.inputs.set(&row).map_err(BackendError)?;
            autoreleasepool(|_| self.predict(&mut out)).map_err(BackendError)?;
        }
        Ok(out)
    }
}

/// One position's inputs, the spatial ones in NCHW.
struct Row<'a> {
    spatial: &'a [f32],
    global: &'a [f32],
    mask: &'a [f32],
    meta: Option<&'a [f32]>,
}

impl CoreMlHandle {
    /// `CoreMLComputeHandle.runSingleInference`: the prediction of the position in
    /// `self.inputs`, its outputs added to `out`, the policy in NHWC.
    fn predict(&self, out: &mut NetOutput) -> Result<(), String> {
        let d = self.dims;
        // SAFETY: the provider's arrays read `self.inputs`, which nothing writes meanwhile.
        let prediction = unsafe {
            self.model
                .predictionFromFeatures_error(ProtocolObject::from_ref(&*self.inputs.provider))
        }
        .map_err(|e| format!("Core ML prediction failed: {}", ns_error(&e)))?;
        let hw = d.nn_x * d.nn_y;
        let names = &self.outputs;
        let policy = output(&prediction, &names.policy, d.policy * hw)?;
        out.policy.extend(policy_to_nhwc(&policy, 1, d.policy, hw));
        out.policy_pass
            .extend(output(&prediction, &names.policy_pass, d.policy)?);
        out.value
            .extend(output(&prediction, &names.value, VALUE_CHANNELS)?);
        out.score_value
            .extend(output(&prediction, &names.score_value, d.score_value)?);
        out.ownership
            .extend(output(&prediction, &names.ownership, hw)?);
        Ok(())
    }
}

/// An array of `shape` in row-major order over `values`, which it does not copy and Core ML
/// only reads: `values` must stay where it is for as long as the array is used.
fn wrap(values: &[f32], shape: &[usize]) -> Result<Retained<MLMultiArray>, String> {
    if values.len() != shape.iter().product::<usize>() {
        return Err(format!("{} values for the shape {shape:?}", values.len()));
    }
    let mut strides = vec![1; shape.len()];
    for k in (0..shape.len().saturating_sub(1)).rev() {
        strides[k] = strides[k + 1] * shape[k + 1];
    }
    let numbers = |v: &[usize]| {
        let n: Vec<_> = v.iter().map(|&x| NSNumber::new_usize(x)).collect();
        NSArray::from_retained_slice(&n)
    };
    let data = NonNull::new(values.as_ptr().cast_mut().cast::<c_void>())
        .ok_or("an input with no values")?;
    // SAFETY: `data` holds the values of `shape` and `strides`, without a deallocator since the
    // slice stays the caller's; Core ML does not write to an input.
    let array = unsafe {
        MLMultiArray::initWithDataPointer_shape_dataType_strides_deallocator_error(
            MLMultiArray::alloc(),
            data,
            &numbers(shape),
            MLMultiArrayDataType::Float32,
            &numbers(&strides),
            None,
        )
    };
    array.map_err(|e| format!("Core ML could not make an input: {}", ns_error(&e)))
}

/// The prediction's inputs by name.
fn features(
    inputs: &[(&str, Retained<MLMultiArray>)],
) -> Result<Retained<MLDictionaryFeatureProvider>, String> {
    let keys: Vec<_> = inputs.iter().map(|(k, _)| NSString::from_str(k)).collect();
    // SAFETY: arrays made by `wrap`.
    let values: Vec<_> = inputs
        .iter()
        .map(|(_, v)| unsafe { MLFeatureValue::featureValueWithMultiArray(v) })
        .collect();
    let key_refs: Vec<&NSString> = keys.iter().map(|k| &**k).collect();
    let value_refs: Vec<&AnyObject> = values
        .iter()
        .map(|v| {
            let object: &AnyObject = v;
            object
        })
        .collect();
    let dict = NSDictionary::<NSString, AnyObject>::from_slices(&key_refs, &value_refs);
    // SAFETY: a dictionary of feature values by name.
    let provider = unsafe {
        MLDictionaryFeatureProvider::initWithDictionary_error(
            MLDictionaryFeatureProvider::alloc(),
            &dict,
        )
    };
    provider.map_err(|e| format!("Core ML could not take the inputs: {}", ns_error(&e)))
}

/// The output `name` in row-major order, which must hold `count` values.
fn output(
    prediction: &ProtocolObject<dyn MLFeatureProvider>,
    name: &NSString,
    count: usize,
) -> Result<Vec<f32>, String> {
    // SAFETY: a prediction's features.
    let array = unsafe { prediction.featureValueForName(name) }
        .and_then(|v| unsafe { v.multiArrayValue() })
        .ok_or_else(|| format!("the Core ML model has no output {name}"))?;
    let values = read(&array)?;
    if values.len() != count {
        return Err(format!(
            "the output {name} has {} values, not {count}",
            values.len()
        ));
    }
    Ok(values)
}

/// An array's values in row-major order, in f32. `copyMultiArray`, which reads f32 only; an
/// fp16 output is read too.
fn read(array: &MLMultiArray) -> Result<Vec<f32>, String> {
    let dims = |a: &NSArray<NSNumber>| -> Result<Vec<usize>, String> {
        a.iter()
            .map(|n| usize::try_from(n.integerValue()).map_err(|e| e.to_string()))
            .collect()
    };
    // SAFETY: an output array's shape, strides and type.
    let (shape, strides, kind) = unsafe {
        (
            dims(&array.shape())?,
            dims(&array.strides())?,
            array.dataType(),
        )
    };
    let storage = RefCell::new(Err("Core ML gave no bytes".to_owned()));
    let block = StackBlock::new(|bytes: NonNull<c_void>, size: NSInteger| {
        let size = usize::try_from(size).unwrap_or(0);
        *storage.borrow_mut() = storage_of(bytes, size, kind);
    });
    // SAFETY: the block reads the bytes while Core ML holds them.
    unsafe { array.getBytesWithHandler(&block) };
    dense(&storage.into_inner()?, &shape, &strides)
}

/// The `size` bytes at `bytes` as f32, from f32 or fp16.
fn storage_of(
    bytes: NonNull<c_void>,
    size: usize,
    kind: MLMultiArrayDataType,
) -> Result<Vec<f32>, String> {
    if kind == MLMultiArrayDataType::Float32 {
        let n = size / size_of::<f32>();
        // SAFETY: Core ML gives `size` bytes of f32 at `bytes`, aligned for them.
        let values = unsafe { std::slice::from_raw_parts(bytes.cast::<f32>().as_ptr(), n) };
        Ok(values.to_vec())
    } else if kind == MLMultiArrayDataType::Float16 {
        let n = size / size_of::<f16>();
        // SAFETY: Core ML gives `size` bytes of fp16 at `bytes`, aligned for them.
        let values = unsafe { std::slice::from_raw_parts(bytes.cast::<f16>().as_ptr(), n) };
        Ok(values.iter().map(|v| v.to_f32()).collect())
    } else {
        Err(format!("an output of Core ML type {}, not a float", kind.0))
    }
}
