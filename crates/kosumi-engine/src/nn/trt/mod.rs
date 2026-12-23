//! The TensorRT backend, as KataGo 1.19.0's (`cpp/neuralnet/trtbackend.cpp`) on its default
//! path: the model is written as an ONNX graph (`nn::onnx`), TensorRT's ONNX parser builds the
//! network from it, and the engine runs it. TensorRT's API is C++ only, so `shim.cpp` wraps the
//! part this needs in a few C functions (DIFFERENCES.md).
//!
//! The engine built is saved in `trtcache` under the home data directory and used again at the
//! next start, as KataGo built with `CACHE_TENSORRT_PLAN` does; without the plan cache
//! (`TrtSettings::plan_cache`), as KataGo's default, the engine is built at every start with a
//! timing cache there that makes later builds quicker (DIFFERENCES.md).

use std::ffi::{CStr, CString, c_char, c_int};
use std::path::{Path, PathBuf};
use std::ptr::NonNull;
use std::sync::Arc;
use std::time::Instant;

use sha2::Digest;

use super::backend::{
    BackendError, BatchPolicy, ComputeContext, ComputeHandle, ContextParams, HandleParams,
    LoadedModel, ModelHeader, NetInput, NetOutput,
};
use super::desc::{ModelDesc, ModelError};
use super::onnx::{OnnxModel, OnnxParams};
use super::profile::{self, Steps};
use super::tensor_limits::{
    MAX_ELEMENTS_INT32_INDEXED, Projections, check_max_batch_size_fits, max_channels_per_position,
};

/// KataGo `ModelParser::tuneSalt`, which keys the timing caches.
const TUNE_SALT: i32 = 9;
/// Not in KataGo: ends the parameters saved with a plan of an fp16 engine, whose mask nodes are
/// fixed to fp16 (`OnnxModel::mask_node_names`), and the name of its timing cache, so that a
/// plan saved before they were, which may be the slow one, is built again, and without the
/// timings that led to it. Changing it rebuilds every saved fp16 plan once, and times every
/// tactic of an fp16 engine again once. It was `_maskfp16` while only the plans had it: a
/// plan with that mark may have been built with the timings from before, so the mark changed
/// when the timing cache took it.
const MASK_FP16_MARK: &str = "_maskfp16v2";
/// Room for the shim's error messages.
const ERR_LEN: usize = 4096;

/// What `krs_trt_probe` tells of the library and the GPU.
#[repr(C)]
struct Probe {
    lib_version: c_int,
    header_version: c_int,
    compute_major: c_int,
    has_fast_fp16: c_int,
    device_name: [c_char; 256],
}

/// The sizes `krs_trt_create` builds the engine for.
#[repr(C)]
struct Params {
    nn_x_len: c_int,
    nn_y_len: c_int,
    max_batch_size: c_int,
    num_input_channels: c_int,
    num_input_global_channels: c_int,
    num_input_meta_channels: c_int,
    use_fp16: c_int,
    disable_tf32: c_int,
}

/// The shim's engine, opaque here.
#[repr(C)]
struct KrsTrt {
    _private: [u8; 0],
}

unsafe extern "C" {
    fn krs_trt_set_entry(entry: *const super::nvidia::TrtEntry, note: extern "C" fn(*const c_char));
    fn krs_trt_probe(gpu_idx: c_int, out: *mut Probe, err: *mut c_char, err_len: usize) -> c_int;
    fn krs_trt_create(
        gpu_idx: c_int,
        onnx: *const c_char,
        onnx_len: usize,
        fp32_names: *const *const c_char,
        num_fp32_names: usize,
        fp16_names: *const *const c_char,
        num_fp16_names: usize,
        params: *const Params,
        timing_cache_file: *const c_char,
        plan_cache_file: *const c_char,
        model_sha256: *const c_char,
        plan_params: *const c_char,
        dump_debug_base_path: *const c_char,
        err: *mut c_char,
        err_len: usize,
    ) -> *mut KrsTrt;
    fn krs_trt_row_elts(h: *mut KrsTrt, name: *const c_char) -> i64;
    fn krs_trt_run(
        h: *mut KrsTrt,
        batch: c_int,
        mask: *const f32,
        spatial: *const f32,
        global: *const f32,
        meta: *const f32,
        policy: *mut f32,
        policy_pass: *mut f32,
        value: *mut f32,
        score_value: *mut f32,
        ownership: *mut f32,
        times: *mut f64,
        err: *mut c_char,
        err_len: usize,
    ) -> c_int;
    fn krs_trt_destroy(h: *mut KrsTrt);
}

/// The settings of KataGo's TensorRT backend that this one reads.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct TrtSettings {
    /// `useFP16`: `None` for `auto`, which takes fp16 where the GPU computes it fast.
    pub fp16: Option<bool>,
    /// `homeDataDir`; by default `~/.katago`, as KataGo `HomeData::getHomeDataDir`.
    pub home_data_dir: Option<PathBuf>,
    /// `requireMaxBoardSize`: every board fills the net, so the graph does no masking.
    pub require_exact_nn_len: bool,
    /// `trtTransformerNHWC`, by default true: run a transformer trunk channel-last.
    pub transformer_nhwc: bool,
    /// Computes f32 matrix products and convolutions in full f32 rather than TF32, which
    /// TensorRT uses by default where the GPU has it, as KataGo leaves it to. Not a KataGo
    /// setting: only for checking against f32 references, and set by
    /// `KOSUMI_TRT_NO_TF32=1` (DIFFERENCES.md).
    pub disable_tf32: bool,
    /// Saves the built engine and uses it at the next start, as KataGo built with
    /// `CACHE_TENSORRT_PLAN`; true in [`Self::new`], since building takes 10 to 40 seconds
    /// even with the timing cache (DIFFERENCES.md). `KOSUMI_TRT_NO_PLAN_CACHE=1` turns it
    /// off.
    pub plan_cache: bool,
    /// `trtDumpDebugPlanToDir`: where each engine built writes its graph (`.onnx`), its plan
    /// (`.plan`) and its layers (`.engine.json`), for looking into an engine. As KataGo
    /// without `CACHE_TENSORRT_PLAN`, the engine is then built each time, with detailed
    /// profiling, and no plan is read or saved.
    pub dump_debug_plan_to_dir: Option<PathBuf>,
}

impl TrtSettings {
    /// KataGo's defaults.
    #[must_use]
    pub fn new() -> Self {
        Self {
            transformer_nhwc: true,
            disable_tf32: std::env::var_os("KOSUMI_TRT_NO_TF32").is_some_and(|v| v == "1"),
            plan_cache: std::env::var_os("KOSUMI_TRT_NO_PLAN_CACHE").is_none_or(|v| v != "1"),
            ..Self::default()
        }
    }
}

/// The path the debug dump of an engine starts with, the extensions aside: told apart by the
/// board, the precision and exact or max, so that the engines of one process do not collide.
/// KataGo 1.19.0 `cpp/neuralnet/trtbackend.cpp` `ComputeHandle::ComputeHandle`,
/// `dumpDebugBasePath`.
fn debug_plan_base(
    dir: &Path,
    nn_x_len: usize,
    nn_y_len: usize,
    use_fp16: bool,
    require_exact_nn_len: bool,
) -> PathBuf {
    let fp = if use_fp16 { "fp16" } else { "fp32" };
    let len = if require_exact_nn_len { "exact" } else { "max" };
    dir.join(format!("plan_{nn_x_len}x{nn_y_len}_{fp}_{len}"))
}

fn message(err: &[c_char]) -> String {
    // SAFETY: the shim writes a terminated string into `err`, which starts zeroed.
    unsafe { CStr::from_ptr(err.as_ptr()) }
        .to_string_lossy()
        .into_owned()
}

/// A built engine, freed on drop, with its host buffers. KataGo's `ComputeHandle` and the
/// server thread's `InputBuffers`.
struct Engine {
    ptr: NonNull<KrsTrt>,
    max_batch_size: usize,
    /// KataGo `InputBuffers::maskInputs`.
    mask: Vec<f32>,
    /// KataGo `InputBuffers::spatialInputs`, NCHW.
    spatial: Vec<f32>,
    /// KataGo `InputBuffers::policyResults`, NCHW.
    policy: Vec<f32>,
    /// The times of each step of a run, with `KOSUMI_NN_PROFILE=1`.
    steps: Option<Steps>,
}

impl Drop for Engine {
    fn drop(&mut self) {
        // SAFETY: the pointer came from `krs_trt_create` and is freed once.
        unsafe { krs_trt_destroy(self.ptr.as_ptr()) };
    }
}

/// A model to run on TensorRT. KataGo `LoadedModel`.
pub(crate) struct TrtModel {
    desc: ModelDesc,
    /// Scale 8 was applied to `desc`.
    scale8: bool,
    settings: TrtSettings,
}

impl TrtModel {
    /// `desc` with scale 8 applied to it where that keeps the net the same
    /// (`ModelDesc::applyScale8ToReduceActivations`), as KataGo's `LoadedModel` does.
    ///
    /// # Errors
    ///
    /// Scale 8 cannot be applied to the model.
    pub(crate) fn new(mut desc: ModelDesc, settings: TrtSettings) -> Result<Self, ModelError> {
        let scale8 = desc.apply_scale8_to_reduce_activations()?;
        Ok(Self {
            desc,
            scale8,
            settings,
        })
    }
}

impl LoadedModel for TrtModel {
    fn desc(&self) -> &ModelDesc {
        &self.desc
    }

    fn create_context(
        &self,
        params: &ContextParams,
    ) -> Result<Arc<dyn ComputeContext>, ModelError> {
        Ok(Arc::new(TensorRt::new(self, params)?))
    }
}

/// The GPU and the model's graph, which each server thread builds its engine from. KataGo's
/// `ComputeContext`. KataGo writes the graph for each handle; every handle of an evaluator has
/// the same.
struct TensorRt {
    header: ModelHeader,
    onnx: OnnxModel,
    device_name: String,
    lib_version: i32,
    use_fp16: bool,
    nn_x_len: usize,
    nn_y_len: usize,
    num_input_channels: usize,
    num_input_global_channels: usize,
    num_input_meta_channels: usize,
    num_policy_channels: usize,
    num_score_value_channels: usize,
    /// Of the widest activation tensor.
    max_channels: i32,
    tune_ident: String,
    sha256: String,
    settings: TrtSettings,
}

/// The first `n` bytes of a SHA-256, in hex.
fn hash_ident(s: &str, n: usize) -> String {
    hash_bytes(s.as_bytes(), n)
}

/// [`hash_ident`] of bytes.
fn hash_bytes(bytes: &[u8], n: usize) -> String {
    sha2::Sha256::digest(bytes)
        .iter()
        .take(n)
        .map(|b| format!("{b:02x}"))
        .collect()
}

/// Node names as C strings for the shim. A name with a NUL, which the graph never writes, is
/// left out.
fn c_names<'a>(names: impl Iterator<Item = &'a String>) -> Vec<CString> {
    names
        .filter_map(|n| CString::new(n.as_str()).ok())
        .collect()
}

/// Refuses a `max_batch_size` for which the widest activation tensor, of `channels` for each of
/// the board's `positions`, has too many elements for TensorRT's kernels, which index many tensors
/// with 32-bit ints. KataGo 1.19.0 `trtbackend.cpp` `NeuralNet::createComputeHandle`.
fn check_batch_size(
    max_batch_size: usize,
    channels: i32,
    positions: usize,
) -> Result<(), BackendError> {
    let positions = i64::try_from(positions).unwrap_or(i64::MAX);
    check_max_batch_size_fits(
        "TensorRT",
        &format!("its widest activation tensor, with {channels} values per board position,"),
        max_batch_size,
        positions.saturating_mul(i64::from(channels)),
        MAX_ELEMENTS_INT32_INDEXED,
    )
}

/// KataGo `HomeData::getHomeDataDir` on Unix, and the directory of the program on Windows.
fn home_data_dir(settings: &TrtSettings) -> PathBuf {
    if let Some(dir) = &settings.home_data_dir {
        return dir.clone();
    }
    if cfg!(windows) {
        let exe_dir = std::env::current_exe()
            .ok()
            .and_then(|p| p.parent().map(PathBuf::from));
        return exe_dir.unwrap_or_default().join("KataGoData");
    }
    std::env::var_os("HOME").map_or_else(
        || PathBuf::from("./.katago"),
        |h| PathBuf::from(h).join(".katago"),
    )
}

impl TensorRt {
    /// Writes `model` as an ONNX graph for a net of the size in `params`, and opens GPU 0.
    ///
    /// # Errors
    ///
    /// The graph cannot be written, TensorRT or the GPU is not there, or fp16 is asked of a GPU
    /// that lacks it.
    fn new(model: &TrtModel, params: &ContextParams) -> Result<Self, ModelError> {
        let TrtModel {
            desc,
            scale8,
            settings,
        } = model;
        let (nn_x_len, nn_y_len) = (params.nn_x_len, params.nn_y_len);
        let mut probe = Probe {
            lib_version: 0,
            header_version: 0,
            compute_major: 0,
            has_fast_fp16: 0,
            device_name: [0; 256],
        };
        // TensorRT's libraries, loaded now (`nvidia::trt_entry`), before anything else that
        // starts the GPU, so that a system without them falls back quickly.
        let entry = super::nvidia::trt_entry().map_err(ModelError)?;
        // SAFETY: `entry` holds TensorRT's entry points, valid for the life of the process;
        // `note_from_c` takes the shim's messages and does not unwind.
        unsafe { krs_trt_set_entry(&raw const entry, crate::messages::note_from_c) };
        let mut err = [0 as c_char; ERR_LEN];
        // SAFETY: `probe` and `err` are valid for writes of their sizes.
        if unsafe { krs_trt_probe(0, &raw mut probe, err.as_mut_ptr(), ERR_LEN) } != 0 {
            return Err(ModelError(message(&err)));
        }
        let use_fp16 = match settings.fp16 {
            Some(true) if probe.has_fast_fp16 == 0 => {
                return Err(ModelError(
                    "CUDA device does not support useFP16=true".to_owned(),
                ));
            }
            Some(f) => f,
            None => probe.has_fast_fp16 != 0,
        };
        // KataGo: convnets take false, so that their cache keys do not change with the setting.
        let transformer_nhwc =
            settings.transformer_nhwc && super::onnx::has_transformer(&desc.trunk.blocks);
        let to_i32 = |v: usize| i32::try_from(v).map_err(|_| ModelError("net too large".into()));
        let params = OnnxParams {
            x_len: to_i32(nn_x_len)?,
            y_len: to_i32(nn_y_len)?,
            require_exact_nn_len: settings.require_exact_nn_len,
            transformer_nhwc,
            scale8: *scale8,
        };
        let onnx = super::onnx::build(desc, &desc.sha256, &params, *scale8)?;
        let tune_desc = format!(
            "\"onnxsalt\"({TUNE_SALT})\"nhwc\"({})\"model\"({},{},{},{},{})",
            i32::from(transformer_nhwc),
            desc.model_version,
            desc.num_input_channels,
            desc.num_input_global_channels,
            desc.meta_encoder_version,
            desc.num_input_meta_channels
        );
        let count = |v: i32| usize::try_from(v).unwrap_or(0);
        // SAFETY: the shim wrote a terminated name.
        let device_name = unsafe { CStr::from_ptr(probe.device_name.as_ptr()) }
            .to_string_lossy()
            .into_owned();
        Ok(Self {
            header: desc.into(),
            onnx,
            device_name,
            lib_version: probe.lib_version,
            use_fp16,
            nn_x_len,
            nn_y_len,
            num_input_channels: count(desc.num_input_channels),
            num_input_global_channels: count(desc.num_input_global_channels),
            num_input_meta_channels: count(desc.num_input_meta_channels),
            num_policy_channels: count(desc.num_policy_channels),
            num_score_value_channels: count(desc.num_score_value_channels),
            max_channels: max_channels_per_position(desc, Projections::Separate),
            tune_ident: hash_ident(&tune_desc, 6),
            sha256: desc.sha256.clone(),
            settings: TrtSettings {
                transformer_nhwc,
                ..settings.clone()
            },
        })
    }

    /// `trtcache` under the home data directory, made if missing.
    fn cache_dir(&self) -> Result<PathBuf, BackendError> {
        let dir = home_data_dir(&self.settings).join("trtcache");
        std::fs::create_dir_all(&dir).map_err(|e| {
            BackendError(format!(
                "TensorRT backend: could not make {}: {e}",
                dir.display()
            ))
        })?;
        Ok(dir)
    }

    /// The path the debug dump starts with, its directory made if missing; `None` without
    /// `trtDumpDebugPlanToDir`.
    fn debug_plan_base(&self) -> Result<Option<PathBuf>, BackendError> {
        let Some(dir) = &self.settings.dump_debug_plan_to_dir else {
            return Ok(None);
        };
        std::fs::create_dir_all(dir).map_err(|e| {
            BackendError(format!(
                "TensorRT backend: could not make {}: {e}",
                dir.display()
            ))
        })?;
        Ok(Some(debug_plan_base(
            dir,
            self.nn_x_len,
            self.nn_y_len,
            self.use_fp16,
            self.settings.require_exact_nn_len,
        )))
    }

    /// KataGo's plan cache file with `CACHE_TENSORRT_PLAN`, and the parameters saved after the
    /// plan and the model's hash, which must match for it to be used. Not in KataGo: they end with
    /// a hash of the graph, so that a plan is not used once a version writes the graph differently.
    fn plan_cache_file(&self, max_batch_size: usize) -> Result<(PathBuf, String), BackendError> {
        let build_mode = if self.settings.transformer_nhwc {
            "onnxnh"
        } else {
            "onnx"
        };
        let len = if self.settings.require_exact_nn_len {
            "ex"
        } else {
            "mx"
        };
        let device = hash_ident(&self.device_name, 4);
        let fp = if self.use_fp16 { 16 } else { 32 };
        // Not in KataGo: the checks' setting that turns TF32 off changes the engine too.
        let tf32 = if self.settings.disable_tf32 {
            "_notf32"
        } else {
            ""
        };
        let (y, x) = (self.nn_y_len, self.nn_x_len);
        let file = format!(
            "trt-{}_gpu-{device}_net-{}_s{TUNE_SALT}_{build_mode}_{len}{y}x{x}_b{max_batch_size}_fp{fp}{tf32}",
            self.lib_version, self.header.name
        );
        let mask = mask_mark(self.use_fp16);
        let params = format!(
            "_{}_{device}_s{TUNE_SALT}_{build_mode}_{len}_{y}_{x}_{max_batch_size}_{fp}{tf32}_{}{mask}",
            self.lib_version,
            hash_bytes(&self.onnx.bytes, 8)
        );
        Ok((self.cache_dir()?.join(file), params))
    }

    /// KataGo's timing cache file, without `CACHE_TENSORRT_PLAN`. Not in KataGo: the name of an
    /// fp16 engine's ends with `MASK_FP16_MARK`. A cache written before the mask nodes were fixed
    /// to fp16 keeps the timings of the slow pick, and an engine built with it stays about 20%
    /// slower (b10c128) though the nodes are fixed (DIFFERENCES.md).
    fn timing_cache_file(&self, max_batch_size: usize) -> Result<PathBuf, BackendError> {
        let dir = self.cache_dir()?;
        Ok(dir.join(
            format!(
                "trt-{}_gpu-{}_tune-{}_{}{}x{}_b{}_fp{}",
                self.lib_version,
                hash_ident(&self.device_name, 4),
                self.tune_ident,
                if self.settings.require_exact_nn_len {
                    "ex"
                } else {
                    "mx"
                },
                self.nn_y_len,
                self.nn_x_len,
                max_batch_size,
                if self.use_fp16 { 16 } else { 32 }
            ) + if self.settings.disable_tf32 {
                "_notf32"
            } else {
                ""
            } + mask_mark(self.use_fp16),
        ))
    }

    /// Builds the engine for batches of up to `max_batch_size`. KataGo
    /// `ComputeHandle::ComputeHandle`.
    fn build(&self, max_batch_size: usize) -> Result<Engine, BackendError> {
        check_batch_size(
            max_batch_size,
            self.max_channels,
            self.nn_x_len * self.nn_y_len,
        )?;
        let c_path = |p: PathBuf| {
            CString::new(p.to_string_lossy().into_owned())
                .map_err(|_| BackendError("TensorRT backend: bad cache path".to_owned()))
        };
        let cache = c_path(self.timing_cache_file(max_batch_size)?)?;
        let dump = self.debug_plan_base()?.map(c_path).transpose()?;
        // KataGo needs the model's 64-digit hash to check a saved plan. A dumped engine is built
        // each time: its plan carries the detailed profiling the dump needs.
        let plan = if dump.is_none() && self.settings.plan_cache && self.sha256.len() == 64 {
            let (file, params) = self.plan_cache_file(max_batch_size)?;
            let text = |s: &str| {
                CString::new(s).map_err(|_| BackendError("TensorRT backend: bad plan key".into()))
            };
            Some((c_path(file)?, text(&self.sha256)?, text(&params)?))
        } else {
            None
        };
        let plan_ptr = |i: usize| {
            plan.as_ref().map_or(std::ptr::null(), |p| match i {
                0 => p.0.as_ptr(),
                1 => p.1.as_ptr(),
                _ => p.2.as_ptr(),
            })
        };
        let onnx = &self.onnx;
        let names = c_names(
            onnx.trunk_tip_and_head_node_names
                .iter()
                .chain(&onnx.rms_norm_node_names),
        );
        let name_ptrs: Vec<*const c_char> = names.iter().map(|n| n.as_ptr()).collect();
        // Not in KataGo: the mask nodes an fp16 engine runs in fp16 (the shim, DIFFERENCES.md).
        let mask_names = c_names(onnx.mask_node_names.iter());
        let mask_name_ptrs: Vec<*const c_char> = mask_names.iter().map(|n| n.as_ptr()).collect();
        let to_c = |v: usize| {
            c_int::try_from(v).map_err(|_| BackendError("TensorRT backend: too large".into()))
        };
        let params = Params {
            nn_x_len: to_c(self.nn_x_len)?,
            nn_y_len: to_c(self.nn_y_len)?,
            max_batch_size: to_c(max_batch_size)?,
            num_input_channels: to_c(self.num_input_channels)?,
            num_input_global_channels: to_c(self.num_input_global_channels)?,
            num_input_meta_channels: to_c(self.num_input_meta_channels)?,
            use_fp16: c_int::from(self.use_fp16),
            disable_tf32: c_int::from(self.settings.disable_tf32),
        };
        let mut err = [0 as c_char; ERR_LEN];
        // SAFETY: every pointer is valid for the call, and the lengths are theirs.
        let ptr = unsafe {
            krs_trt_create(
                0,
                self.onnx.bytes.as_ptr().cast(),
                self.onnx.bytes.len(),
                name_ptrs.as_ptr(),
                name_ptrs.len(),
                mask_name_ptrs.as_ptr(),
                mask_name_ptrs.len(),
                &raw const params,
                cache.as_ptr(),
                plan_ptr(0),
                plan_ptr(1),
                plan_ptr(2),
                dump.as_ref().map_or(std::ptr::null(), |d| d.as_ptr()),
                err.as_mut_ptr(),
                ERR_LEN,
            )
        };
        let area = self.nn_x_len * self.nn_y_len;
        let engine = Engine {
            ptr: NonNull::new(ptr).ok_or_else(|| BackendError(message(&err)))?,
            max_batch_size,
            mask: vec![0.0; max_batch_size * area],
            spatial: vec![0.0; max_batch_size * self.num_input_channels * area],
            policy: vec![0.0; max_batch_size * self.num_policy_channels * area],
            steps: profile::enabled().then(|| {
                Steps::new(
                    "TensorRT run",
                    &[
                        "to NCHW",
                        "inputs in",
                        "shapes and enqueue",
                        "GPU wait",
                        "outputs out",
                        "from NCHW",
                    ],
                )
            }),
        };
        self.check_sizes(&engine)?;
        Ok(engine)
    }

    /// Checks that the engine's tensors have the sizes the copies assume.
    fn check_sizes(&self, engine: &Engine) -> Result<(), BackendError> {
        let area = self.nn_x_len * self.nn_y_len;
        let mut want = vec![
            ("InputMask", area),
            ("InputSpatial", self.num_input_channels * area),
            ("InputGlobal", self.num_input_global_channels),
            ("OutputPolicy", self.num_policy_channels * area),
            ("OutputPolicyPass", self.num_policy_channels),
            ("OutputValue", 3),
            ("OutputScoreValue", self.num_score_value_channels),
            ("OutputOwnership", area),
        ];
        if self.num_input_meta_channels > 0 {
            want.push(("InputMeta", self.num_input_meta_channels));
        }
        for (name, n) in want {
            let c = CString::new(name).unwrap_or_default();
            // SAFETY: the engine is live and the name is terminated.
            let got = unsafe { krs_trt_row_elts(engine.ptr.as_ptr(), c.as_ptr()) };
            if usize::try_from(got).ok() != Some(n) {
                return Err(BackendError(format!(
                    "TensorRT backend: {name} has {got} elements per row, expected {n}"
                )));
            }
        }
        Ok(())
    }

    /// Runs one batch on a built engine. KataGo `NeuralNet::getOutput`.
    fn run(&self, engine: &mut Engine, input: &NetInput<'_>) -> Result<NetOutput, BackendError> {
        let start = Instant::now();
        let (n, area) = (input.batch, self.nn_x_len * self.nn_y_len);
        let c = self.num_input_channels;
        // NHWC to NCHW, and the mask, channel 0, into the engine's host buffers.
        let spatial = &mut engine.spatial[..n * c * area];
        let mask = &mut engine.mask[..n * area];
        for b in 0..n {
            for p in 0..area {
                let src = &input.spatial[(b * area + p) * c..(b * area + p + 1) * c];
                for (ch, &v) in src.iter().enumerate() {
                    spatial[(b * c + ch) * area + p] = v;
                }
                mask[b * area + p] = src[0];
            }
        }
        let pc = self.num_policy_channels;
        let mut out = NetOutput {
            policy: vec![0.0f32; n * pc * area],
            policy_pass: vec![0.0f32; n * pc],
            value: vec![0.0f32; n * 3],
            score_value: vec![0.0f32; n * self.num_score_value_channels],
            ownership: vec![0.0f32; n * area],
        };
        let meta = match (self.num_input_meta_channels, input.meta) {
            (0, _) => std::ptr::null(),
            (m, Some(meta)) if meta.len() == n * m => meta.as_ptr(),
            _ => {
                return Err(BackendError(
                    "TensorRT backend: the net takes metadata inputs".to_owned(),
                ));
            }
        };
        let batch = c_int::try_from(n).map_err(|_| BackendError("batch too large".into()))?;
        let mut err = [0 as c_char; ERR_LEN];
        let mut times = [0.0f64; 4];
        let times_ptr = if engine.steps.is_some() {
            times.as_mut_ptr()
        } else {
            std::ptr::null_mut()
        };
        let converted = Instant::now();
        // SAFETY: the engine is live and was built for batches of up to `n` (checked by the
        // caller); every buffer holds `n` rows of the sizes `check_sizes` confirmed, and `times`
        // is null or holds 4.
        let rc = unsafe {
            krs_trt_run(
                engine.ptr.as_ptr(),
                batch,
                engine.mask.as_ptr(),
                engine.spatial.as_ptr(),
                input.global.as_ptr(),
                meta,
                engine.policy.as_mut_ptr(),
                out.policy_pass.as_mut_ptr(),
                out.value.as_mut_ptr(),
                out.score_value.as_mut_ptr(),
                out.ownership.as_mut_ptr(),
                times_ptr,
                err.as_mut_ptr(),
                ERR_LEN,
            )
        };
        if rc != 0 {
            return Err(BackendError(message(&err)));
        }
        let ran = Instant::now();
        // NCHW to NHWC.
        for b in 0..n {
            for ch in 0..pc {
                for p in 0..area {
                    out.policy[(b * area + p) * pc + ch] = engine.policy[(b * pc + ch) * area + p];
                }
            }
        }
        if let Some(steps) = &mut engine.steps {
            let now = Instant::now();
            steps.add(&[
                profile::ms(start, converted),
                times[0],
                times[1],
                times[2],
                times[3],
                profile::ms(ran, now),
            ]);
        }
        Ok(out)
    }
}

impl ComputeContext for TensorRt {
    fn name(&self) -> &'static str {
        "tensorrt"
    }

    fn device(&self) -> String {
        self.device_name.clone()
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
    ) -> Result<Box<dyn ComputeHandle>, BackendError> {
        Ok(Box::new(TrtHandle {
            engine: self.build(params.max_batch_size)?,
            context: self,
        }))
    }
}

/// One server thread's engine. KataGo `ComputeHandle`.
struct TrtHandle {
    engine: Engine,
    context: Arc<TensorRt>,
}

impl ComputeHandle for TrtHandle {
    fn is_using_fp16(&self) -> bool {
        self.context.use_fp16
    }

    fn get_output(&mut self, input: &NetInput<'_>) -> Result<NetOutput, BackendError> {
        let ctx = &self.context;
        if input.x_len != ctx.nn_x_len || input.y_len != ctx.nn_y_len {
            return Err(BackendError(format!(
                "TensorRT backend: the engine is built for {}x{}, not {}x{}",
                ctx.nn_x_len, ctx.nn_y_len, input.x_len, input.y_len
            )));
        }
        if input.batch > self.engine.max_batch_size {
            return Err(BackendError(format!(
                "TensorRT backend: the engine is built for batches of {}, not {}",
                self.engine.max_batch_size, input.batch
            )));
        }
        ctx.run(&mut self.engine, input)
    }
}

/// What ends the names that depend on how the mask nodes of an engine are built: the mark for
/// an fp16 engine, nothing for an fp32 one, whose nodes were not changed.
fn mask_mark(use_fp16: bool) -> &'static str {
    if use_fp16 { MASK_FP16_MARK } else { "" }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn debug_dumps_are_named_by_board_precision_and_exactness() {
        let dir = Path::new("dump");
        assert_eq!(
            debug_plan_base(dir, 19, 13, true, false),
            dir.join("plan_19x13_fp16_max")
        );
        assert_eq!(
            debug_plan_base(dir, 9, 9, false, true),
            dir.join("plan_9x9_fp32_exact")
        );
    }

    #[test]
    fn only_fp16_names_carry_the_mask_mark() {
        assert_eq!(mask_mark(true), "_maskfp16v2");
        assert_eq!(mask_mark(false), "");
    }

    #[test]
    fn batches_too_large_for_32_bit_ints_are_refused() {
        // 2^31 - 2^24 elements at 1152 channels over 361 positions: 5123 rows.
        assert!(check_batch_size(5123, 1152, 361).is_ok());
        let e = check_batch_size(5124, 1152, 361).unwrap_err().0;
        assert!(e.contains("at most 5123 is supported"), "{e}");
    }

    /// A handle for batches of up to `max` on 19x19.
    fn handle(desc: &ModelDesc, settings: TrtSettings, max: usize) -> Box<dyn ComputeHandle> {
        // The tests read the raw outputs, so without scale 8.
        let model = TrtModel {
            desc: desc.clone(),
            scale8: false,
            settings,
        };
        let context = model.create_context(&ContextParams::unlogged(19)).unwrap();
        let params = HandleParams {
            max_batch_size: max,
            server_thread_idx: 0,
        };
        context.create_handle(&params).unwrap()
    }

    /// Inputs for `batch` rows, different in each row, from a fixed pseudo-random sequence that
    /// starts at `seed`.
    fn rows(desc: &ModelDesc, batch: usize, seed: u32) -> (Vec<f32>, Vec<f32>) {
        let c = desc.num_input_channels as usize;
        let g = desc.num_input_global_channels as usize;
        let mut x = seed.wrapping_mul(2_654_435_761).wrapping_add(1);
        let mut next = move || {
            x ^= x << 13;
            x ^= x >> 17;
            x ^= x << 5;
            if x.is_multiple_of(3) { 1.0 } else { 0.0 }
        };
        let mut spatial: Vec<f32> = (0..batch * 361 * c).map(|_| next()).collect();
        // The first channel is the board's mask: all on, for the 19x19 board.
        for p in 0..batch * 361 {
            spatial[p * c] = 1.0;
        }
        let global = (0..batch * g).map(|_| next() * 0.5).collect();
        (spatial, global)
    }

    /// Batches whose sizes change from call to call, as the server's do, each on the context
    /// whose input shapes were last set for another size: each row must come out as it does
    /// alone.
    /// Run with `--ignored` on an NVIDIA GPU.
    #[test]
    #[ignore = "needs an NVIDIA GPU, and builds an engine for minutes the first time"]
    fn batches_of_changing_sizes_match_rows_alone() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let model = root.join("reference/model/kata1-b10c128-s1141046784-d204142634.txt.gz");
        let desc = ModelDesc::load(&model).unwrap();
        let c = desc.num_input_channels as usize;
        let g = desc.num_input_global_channels as usize;
        let settings = TrtSettings {
            fp16: Some(false),
            disable_tf32: true,
            home_data_dir: Some(root.join("build/trt-home")),
            ..TrtSettings::new()
        };
        let mut net = handle(&desc, settings, 8);
        let mut run = |spatial: &[f32], global: &[f32], batch| {
            let input = NetInput {
                batch,
                x_len: 19,
                y_len: 19,
                spatial,
                global,
                meta: None,
            };
            net.get_output(&input).unwrap()
        };
        for (i, batch) in [3, 1, 5, 3, 8, 1, 3].into_iter().enumerate() {
            let (spatial, global) = rows(&desc, batch, u32::try_from(i).unwrap());
            let together = run(&spatial, &global, batch);
            for r in 0..batch {
                let alone = run(
                    &spatial[r * 361 * c..(r + 1) * 361 * c],
                    &global[r * g..(r + 1) * g],
                    1,
                );
                let pairs = [
                    (&together.policy, &alone.policy),
                    (&together.value, &alone.value),
                    (&together.score_value, &alone.score_value),
                    (&together.ownership, &alone.ownership),
                ];
                for (all, one) in pairs {
                    let n = one.len();
                    for (a, b) in all[r * n..(r + 1) * n].iter().zip(one) {
                        assert!((a - b).abs() < 1e-3, "batch {batch}, row {r}: {a} and {b}");
                    }
                }
            }
        }
    }

    /// How long one call takes for small batches on engines built for 1, 4 and 64: run with
    /// `--ignored --nocapture` on an NVIDIA GPU.
    #[test]
    #[ignore = "needs an NVIDIA GPU, and builds engines for minutes the first time"]
    fn small_batches_on_engines_of_each_size() {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        let model = root.join("reference/model/kata1-b10c128-s1141046784-d204142634.txt.gz");
        let desc = ModelDesc::load(&model).unwrap();
        let c = desc.num_input_channels as usize;
        let g = desc.num_input_global_channels as usize;
        for max in [1, 4, 64] {
            let settings = TrtSettings {
                fp16: Some(true),
                home_data_dir: Some(root.join("build/trt-home")),
                ..TrtSettings::new()
            };
            let mut net = handle(&desc, settings, max);
            for batch in [1, 4] {
                if batch > max {
                    continue;
                }
                let mut spatial = vec![0.0f32; batch * 361 * c];
                for p in 0..batch * 361 {
                    spatial[p * c] = 1.0;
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
                net.get_output(&input).unwrap();
                let start = std::time::Instant::now();
                for _ in 0..200 {
                    net.get_output(&input).unwrap();
                }
                let ms = start.elapsed().as_secs_f64() * 1000.0 / 200.0;
                eprintln!("engine for {max}, batch {batch}: {ms:.2} ms per call");
            }
        }
    }
}
