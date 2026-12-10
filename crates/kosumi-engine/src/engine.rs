//! The in-process engine: request lines in, response lines out, as KataGo's `analysis`
//! command reads stdin and writes stdout.

use std::fmt;
use std::path::PathBuf;

use std::sync::mpsc::{self, Sender};
use std::sync::{Arc, Mutex, PoisonError};
use std::thread::JoinHandle;

use crate::analysis::{Analyzer, ModelInfo, RequestHandler, parse_report_analysis_winrates};
use crate::benchmark::{BenchmarkRunner, BenchmarkSetup};
use crate::config::{Config, ConfigError};
use crate::core::rand::Rand;
use crate::dispatch::{self, Dispatch};
use crate::json_format::to_katago_json;
use crate::nn::backend::{BackendKind, BatchPolicy};
use crate::nn::desc::{ModelDesc, ModelError};
use crate::nn::eval::{NNEvaluator, WeightPrecision};
use crate::nn::inputs::MAX_BOARD_LEN;
use crate::query::QuerySettings;
use crate::search::params::SearchParams;

/// The batch size of a CPU backend, whatever is asked.
///
/// # Where this differs from KataGo on purpose
///
/// KataGo 1.18.1 fixes it at 2 (`cpp/program/setup.cpp` `initializeNNEvaluator`,
/// `BatchPolicy::CpuLocal`): its comment says batching does not help the CPU and 2 saves
/// memory. Here it is 1 (DIFFERENCES.md). A batch of 2 runs
/// both positions on one server thread, one after the other, while another server thread
/// and its core sit idle: with an app's 4 search threads and 4 server threads, two batches
/// of 2 used half the cores. Measured on Linux with b10c128: the benchmark's 4 threads went
/// from about 178 to 255 visits/s (8 to 16 threads about the same), five analysis requests
/// from 13.5 s to 10.3 s, and their peak memory from 135 MB to 98 MB, since each server
/// thread keeps scratch buffers for its largest batch.
pub(crate) const CPU_MAX_BATCH_SIZE: usize = 1;

/// The name this engine reports in [`StartInfo::engine_name`].
pub const ENGINE_NAME: &str = "kosumi-engine";

/// The version of this engine, as it reports it in [`StartInfo::engine_version`].
///
/// A caller can read it before [`Engine::start`], for example to tag what it writes
/// before starting the engine.
///
/// # Examples
///
/// ```
/// assert_eq!(kosumi_engine::ENGINE_VERSION, env!("CARGO_PKG_VERSION"));
/// ```
pub const ENGINE_VERSION: &str = env!("CARGO_PKG_VERSION");

/// What KataGo's `analysis` command takes on its command line.
#[derive(Debug, Clone, Default, PartialEq, Eq)]
pub struct EngineArgs {
    /// `-model`: the main model file.
    pub model: PathBuf,
    /// `-human-model`: the human SL model file, if any.
    pub human_model: Option<PathBuf>,
    /// `-config`: config files. The first is read, each later one overrides it.
    pub configs: Vec<PathBuf>,
    /// `-override-config`: `key=value, key=value` overrides, applied in order.
    pub override_configs: Vec<String>,
    /// Where the nets run. Not a KataGo option: KataGo picks this when it is built.
    /// [`BackendKind::Auto`] takes the first that starts (DIFFERENCES.md).
    pub backend: BackendKind,
    /// A folder holding NVIDIA's runtime libraries (TensorRT, cuBLAS, cuDNN, NVRTC), looked in
    /// before the executable's folder and the system's (`nn::nvidia`). Not a KataGo option:
    /// KataGo is built with them.
    pub nvidia_runtime_dir: Option<PathBuf>,
    /// Tries again, with [`BackendKind::Auto`], the backends whose start stopped the process
    /// before ([`SkipReason::StoppedLastTime`]), as after the libraries were mended. Not a
    /// KataGo option.
    pub retry_stopped_backends: bool,
    /// The folder where the engine keeps its data: TensorRT's built engines and timing
    /// caches, OpenCL's tuning, the record of backend starts ([`SkipReason::StoppedLastTime`])
    /// and Metal's choice of net. It is KataGo's `homeDataDir`, and replaces that config key
    /// when given (the key then reads this path, as [`StartInfo::config`] shows). Without
    /// either, KataGo's default: `KataGoData` beside the program on Windows, `~/.katago`
    /// elsewhere. Not a KataGo option; an app should give a folder of its own.
    pub home_data_dir: Option<PathBuf>,
}

/// A backend that [`BackendKind::Auto`] tried before the one it started, or passed over.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct SkippedBackend {
    /// The backend, as [`BackendKind::label`] names it.
    pub backend: &'static str,
    /// Why it is not the one running.
    pub reason: SkipReason,
}

/// Why [`BackendKind::Auto`] did not start a backend.
#[derive(Debug, Clone, PartialEq, Eq)]
pub enum SkipReason {
    /// It could not start, such as when its libraries are not installed; the message says why.
    Failed(String),
    /// An earlier start stopped the whole process while starting it, as a library that does
    /// not match the driver can; or the program was closed during that start, which for
    /// TensorRT's first start can take minutes. It is passed over, and reported at every start,
    /// until its libraries or this engine change, or [`EngineArgs::retry_stopped_backends`]
    /// (DIFFERENCES.md).
    StoppedLastTime {
        /// When that start began, in seconds since the Unix epoch.
        since_unix_secs: u64,
    },
}

/// What the engine reports once it has started, so that a caller can tell which engine runs.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct StartInfo {
    /// [`ENGINE_NAME`], to tell this engine from the KataGo executable.
    pub engine_name: &'static str,
    /// [`ENGINE_VERSION`], this crate's version.
    pub engine_version: &'static str,
    /// The KataGo version whose behavior this engine follows.
    pub katago_version: &'static str,
    /// The kind of computation, such as `"CPU"`.
    pub backend: &'static str,
    /// The device the main model runs on, such as the GPU's name and API.
    pub device: String,
    /// The loaded models: the main model, then the human model if any.
    pub models: Vec<ModelInfo>,
    /// The warnings that KataGo writes to stderr at startup about the human model and
    /// `humanSLProfile`, each without its line end.
    pub warnings: Vec<String>,
    /// With [`BackendKind::Auto`], the backends before the one running that were tried and
    /// failed, or passed over, in order. Not in KataGo. A caller may show them at every start,
    /// so that a slower start is noticed (`DIFFERENCES.md`).
    pub skipped_backends: Vec<SkippedBackend>,
    /// The git revision this engine was built from, as `git describe --always --dirty`
    /// gives it (a commit hash, with `-dirty` if files were changed), or `unknown` when it
    /// was built outside a git checkout. Not in KataGo.
    pub git_rev: &'static str,
    /// The settings in effect, as `(key, value)` sorted by key: the config files after
    /// `@include`s, later `-config` files and `-override-config`, with
    /// [`EngineArgs::home_data_dir`] as `homeDataDir`. What KataGo's
    /// `ConfigParser::getAllKeyVals` lists. Not in KataGo's start.
    pub config: Vec<(String, String)>,
    /// What KataGo writes to standard error or its log while starting, such as the OpenCL
    /// tuner's progress and TensorRT's errors, each without its line end. The engine writes
    /// nothing itself; later messages wait for [`crate::take_messages`]. Not in KataGo.
    pub messages: Vec<String>,
}

/// An error that keeps the engine from starting.
#[derive(Debug)]
pub enum StartError {
    /// No `-config` was given.
    MissingConfig,
    /// A config file could not be read or parsed.
    Config(ConfigError),
    /// A model file could not be read or is not a model this engine supports.
    Model(ModelError),
    /// The search parameters in the config cannot be used.
    Params(String),
    /// The writer thread or an analysis thread could not be started.
    Thread(std::io::Error),
}

impl fmt::Display for StartError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        match self {
            Self::MissingConfig => f.write_str("-config CONFIG_FILE_NAME.cfg was not specified"),
            Self::Config(e) => e.fmt(f),
            Self::Model(e) => e.fmt(f),
            Self::Params(e) => f.write_str(e),
            Self::Thread(e) => write!(f, "Could not start a thread: {e}"),
        }
    }
}

impl std::error::Error for StartError {
    fn source(&self) -> Option<&(dyn std::error::Error + 'static)> {
        match self {
            Self::MissingConfig => None,
            Self::Config(e) => Some(e),
            Self::Model(e) => Some(e),
            Self::Params(_) => None,
            Self::Thread(source) => Some(source),
        }
    }
}

impl From<ConfigError> for StartError {
    fn from(e: ConfigError) -> Self {
        Self::Config(e)
    }
}

/// A running engine.
///
/// [`Engine::send`] takes one request line, as a line written to KataGo's stdin. Response lines
/// are passed to the callback given to [`Engine::start`] on the engine's writer thread, in the
/// order KataGo would print them. Dropping the engine, or calling [`Engine::finish`], is like
/// closing KataGo's stdin: every queued response is delivered before it returns.
pub struct Engine {
    handler: Mutex<RequestHandler>,
    dispatch: Option<Arc<Dispatch>>,
    analysis_threads: Vec<JoinHandle<()>>,
    benchmark: Option<Arc<BenchmarkRunner>>,
    responses: Option<Sender<String>>,
    writer: Option<JoinHandle<()>>,
}

impl fmt::Debug for Engine {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("Engine").finish_non_exhaustive()
    }
}

impl Engine {
    /// Reads the configs, opens the models and starts the engine.
    ///
    /// Follows KataGo 1.18.1 `cpp/command/analysis.cpp` `MainCmds::analysis` startup.
    pub fn start(
        args: &EngineArgs,
        on_response: impl FnMut(String) + Send + 'static,
    ) -> Result<(Self, StartInfo), StartError> {
        let config = read_config(args)?;
        // KataGo reads it first; this engine has no `-analysis-threads` argument.
        let num_analysis_threads = config.get_int("numAnalysisThreads", 1, 16384)?;
        let for_deterministic_testing = if config.contains("forDeterministicTesting") {
            config.get_bool("forDeterministicTesting")?
        } else {
            false
        };
        let has_human_model = args.human_model.is_some();
        // KataGo reads the search parameters before it loads the models.
        let default_params = SearchParams::load_for_analysis(&config, has_human_model)
            .map_err(|e| StartError::Params(e.0))?;
        let default_perspective =
            parse_report_analysis_winrates(&config, None).map_err(StartError::Params)?;
        let (nn_x_len, nn_y_len) = nn_len(&config)?;
        let mut descs = Vec::new();
        let mut models = Vec::new();
        for path in std::iter::once(&args.model).chain(&args.human_model) {
            let desc = ModelDesc::load(path).map_err(StartError::Model)?;
            models.push(ModelInfo {
                name: path.display().to_string(),
                internal_name: desc.name.clone(),
                max_batch_size: CPU_MAX_BATCH_SIZE as u32,
                uses_human_sl_profile: desc.meta_encoder_version > 0,
                version: desc.model_version,
                using_fp16: String::new(),
            });
            descs.push(desc);
        }
        let settings = QuerySettings::from_config(&config, descs[0].model_version)?;
        // KataGo MainCmds::analysis.
        let expected_concurrent_evals =
            num_analysis_threads.saturating_mul(default_params.num_threads);
        // KataGo MainCmds::analysis: `seedRand` gives the seeds that the config does not.
        let mut seed_rand = if for_deterministic_testing {
            Rand::from_seed("forDeterministicTesting")
        } else {
            Rand::from_u64_seed(entropy_seed())
        };
        #[cfg(any(feature = "cuda", feature = "tensorrt"))]
        crate::nn::nvidia::look_in(args.nvidia_runtime_dir.as_deref());
        // `Auto` tries the backends in turn (DIFFERENCES.md); any other is the one tried.
        let candidates = match args.backend {
            BackendKind::Auto => BackendKind::auto_order(),
            kind => vec![kind],
        };
        // With `Auto`, a GPU backend whose start stopped the process before is passed over
        // (`trials`); the CPU is always tried.
        let trials = (args.backend == BackendKind::Auto).then(|| {
            crate::trials::Trials::open(
                &home_data_dir(&config),
                crate::trials::fingerprint(args.nvidia_runtime_dir.as_deref()),
                args.retry_stopped_backends,
            )
        });
        let mut skipped_backends = Vec::new();
        let mut started = None;
        let mut started_on = BackendKind::Cpu;
        for (i, &kind) in candidates.iter().enumerate() {
            let recorded = trials.as_ref().filter(|_| kind != BackendKind::Cpu);
            if let Some(stopped) = recorded.and_then(|t| t.stopped(kind.label())) {
                skipped_backends.push(SkippedBackend {
                    backend: kind.label(),
                    reason: SkipReason::StoppedLastTime {
                        since_unix_secs: stopped.since_unix_secs,
                    },
                });
                continue;
            }
            // Each try draws from its own copy, so that the seeds do not depend on the tries.
            let mut rand = seed_rand.clone();
            if let Some(t) = recorded {
                t.begin(kind.label());
            }
            let attempt = start_evaluators(
                &descs,
                &config,
                (nn_x_len, nn_y_len),
                kind,
                &mut rand,
                expected_concurrent_evals,
            );
            if let Some(t) = recorded {
                t.end();
            }
            match attempt {
                Ok(done) => {
                    seed_rand = rand;
                    started = Some(done);
                    started_on = kind;
                    break;
                }
                Err(e) if i + 1 < candidates.len() => {
                    skipped_backends.push(SkippedBackend {
                        backend: kind.label(),
                        reason: SkipReason::Failed(e.to_string()),
                    });
                }
                Err(e) => return Err(e),
            }
        }
        let (mut evaluators, using_fp16) = started.ok_or(StartError::Model(
            crate::nn::desc::ModelError("no backend to run the nets on".to_owned()),
        ))?;
        for model in &mut models {
            model.using_fp16.clone_from(&using_fp16);
        }
        for (model, evaluator) in models.iter_mut().zip(&evaluators) {
            if let Some(n) = evaluator.max_batch_size() {
                model.max_batch_size = u32::try_from(n).unwrap_or(u32::MAX);
            }
        }
        let backend = evaluators[0].backend_name();
        let device = evaluators[0].device();
        let human_evaluator = (evaluators.len() > 1).then(|| evaluators.remove(1));
        let evaluator = evaluators.remove(0);
        // Each analysis thread's seed. KataGo: `uint64ToHexString(seedRand.nextUInt64()) +
        // uint64ToHexString(...)`, whose GCC build draws the right operand first.
        let seeds = (0..num_analysis_threads)
            .map(|_| {
                let (right, left) = (seed_rand.next_u64(), seed_rand.next_u64());
                format!("{left:016X}{right:016X}")
            })
            .collect();
        let benchmark_setup = BenchmarkSetup {
            model: args.model.clone(),
            backend: started_on,
            device: device.clone(),
            params: default_params.clone(),
            max_board_len: nn_x_len.min(nn_y_len),
            make_evaluator: {
                let config = config.clone();
                Box::new(
                    move |desc: &ModelDesc, max_threads: i32, board_size: usize| {
                        benchmark_evaluator(&config, desc, board_size, started_on, max_threads)
                            .map_err(|e| e.to_string())
                    },
                )
            },
        };
        let analyzer = Analyzer {
            evaluator,
            human_evaluator,
            config,
            default_params,
            default_perspective,
            has_human_model,
            models: models.clone(),
            prevent_encore: settings.prevent_encore,
        };
        let warnings = startup_warnings(&analyzer, args.human_model.is_some());
        let config_in_effect = analyzer
            .config
            .iter()
            .map(|(k, v)| (k.to_owned(), v.to_owned()))
            .collect();
        let info = StartInfo {
            engine_name: ENGINE_NAME,
            engine_version: ENGINE_VERSION,
            katago_version: crate::analysis::KATAGO_VERSION,
            backend,
            device,
            models,
            warnings,
            skipped_backends,
            git_rev: env!("KOSUMI_GIT_REV"),
            config: config_in_effect,
            messages: crate::messages::take_messages(),
        };

        let (tx, rx) = mpsc::channel::<String>();
        let mut on_response = on_response;
        let writer = std::thread::Builder::new()
            .name("kosumi-engine-writer".to_owned())
            .spawn(move || rx.into_iter().for_each(&mut on_response))
            .map_err(StartError::Thread)?;
        let analyzer = Arc::new(analyzer);
        let benchmark = Arc::new(BenchmarkRunner::new(benchmark_setup, tx.clone()));
        let (dispatch, analysis_threads) =
            dispatch::start(&analyzer, seeds, &tx).map_err(StartError::Thread)?;
        let engine = Self {
            handler: Mutex::new(RequestHandler::new(
                info.models.clone(),
                settings,
                Some((analyzer, Arc::clone(&dispatch))),
                Some(Arc::clone(&benchmark)),
            )),
            benchmark: Some(benchmark),
            dispatch: Some(dispatch),
            analysis_threads,
            responses: Some(tx),
            writer: Some(writer),
        };
        Ok((engine, info))
    }

    /// Sends one request line. Responses arrive through the callback.
    pub fn send(&self, line: &str) {
        let Some(tx) = &self.responses else {
            return;
        };
        let mut handler = self.handler.lock().unwrap_or_else(PoisonError::into_inner);
        handler.handle_line(line, &mut |value| {
            // The writer only stops when the engine is finished, so this cannot fail.
            let _ = tx.send(to_katago_json(&value));
        });
    }

    /// Waits until every response has been delivered, then stops the engine.
    pub fn finish(mut self) {
        self.shut_down();
    }

    fn shut_down(&mut self) {
        // A benchmark answers first (`terminate` stops it early).
        if let Some(benchmark) = self.benchmark.take() {
            benchmark.finish();
        }
        // As KataGo at the end of stdin: finish the queued requests, then the writes.
        if let Some(dispatch) = self.dispatch.take() {
            dispatch.close();
        }
        for thread in self.analysis_threads.drain(..) {
            // A panic in a search has already been reported by the panic hook.
            let _ = thread.join();
        }
        drop(self.responses.take());
        if let Some(writer) = self.writer.take() {
            // A panic in the callback has already been reported by the panic hook.
            let _ = writer.join();
        }
    }
}

impl Drop for Engine {
    fn drop(&mut self) {
        self.shut_down();
    }
}

/// The prefix of a backend's own config keys. KataGo 1.18.1 `cpp/program/setup.cpp`
/// `backendPrefix`; wgpu, which KataGo lacks, takes `wgpu`.
fn backend_prefix(backend: BackendKind) -> &'static str {
    match backend {
        // Resolved before the config is read for it; the CPU's, as its last choice.
        BackendKind::Cpu | BackendKind::Auto => "eigen",
        #[cfg(feature = "wgpu")]
        BackendKind::Wgpu => "wgpu",
        #[cfg(feature = "cuda")]
        BackendKind::Cuda => "cuda",
        #[cfg(feature = "tensorrt")]
        BackendKind::TensorRt => "trt",
        #[cfg(feature = "metal")]
        BackendKind::Metal => "metal",
        #[cfg(feature = "opencl")]
        BackendKind::OpenCl => "opencl",
    }
}

/// KataGo's `useFP16` setting: `None` for `auto`. KataGo 1.18.1 `cpp/program/setup.cpp`
/// `initializeNNEvaluator`, for server thread 0.
fn fp16_mode(config: &Config, prefix: &str) -> Result<Option<bool>, ConfigError> {
    let key = [
        format!("{prefix}UseFP16-0"),
        "useFP16-0".to_owned(),
        format!("{prefix}UseFP16"),
        "useFP16".to_owned(),
    ]
    .into_iter()
    .find(|k| config.contains(k));
    match key {
        Some(k) => config.get_enabled(&k),
        None => Ok(None),
    }
}

/// How the net's numbers are held. The CPU computes in f32 whatever `useFP16` says, as
/// KataGo's Eigen backend does. CUDA, TensorRT and OpenCL decide for themselves. wgpu takes fp16 (where the
/// adapter has `shader-f16`) only when told to: `auto` keeps f32 until fp16 is measured on
/// real GPUs (DIFFERENCES.md).
fn precision(backend: BackendKind, fp16: Option<bool>) -> WeightPrecision {
    let half = match backend {
        BackendKind::Cpu | BackendKind::Auto => false,
        #[cfg(feature = "wgpu")]
        BackendKind::Wgpu => fp16 == Some(true),
        // CUDA decides for itself (`CudaSettings::fp16`); the CPU-side weights are unused.
        #[cfg(feature = "cuda")]
        BackendKind::Cuda => false,
        // TensorRT decides for itself (`TrtSettings::fp16`); the CPU-side weights are unused.
        #[cfg(feature = "tensorrt")]
        BackendKind::TensorRt => false,
        // Metal Fused computes in fp16 unless `useFP16` is false, which runs KataGo's
        // MPSGraph net in f32 (`metal::metal_backend`).
        #[cfg(feature = "metal")]
        BackendKind::Metal => fp16 != Some(false),
        // OpenCL decides for itself from the tuning (`OpenClSettings::fp16`).
        #[cfg(feature = "opencl")]
        BackendKind::OpenCl => false,
    };
    // Only the GPUs read `fp16`; without them the setting is unused.
    let _ = fp16;
    if half {
        WeightPrecision::F16
    } else {
        WeightPrecision::F32
    }
}

/// The evaluators of the models in `descs` on `backend`, configured and ready, and the
/// `useFP16` the models report (`true`, `false` or `auto`).
fn start_evaluators(
    descs: &[ModelDesc],
    config: &Config,
    nn_len: (usize, usize),
    backend: BackendKind,
    seed_rand: &mut Rand,
    expected_concurrent_evals: i32,
) -> Result<(Vec<NNEvaluator>, String), StartError> {
    let fp16 = fp16_mode(config, backend_prefix(backend))?;
    let using_fp16 = match fp16 {
        Some(true) => "true",
        Some(false) => "false",
        None => "auto",
    }
    .to_owned();
    let precision = precision(backend, fp16);
    let mut evaluators = Vec::new();
    for desc in descs {
        let evaluator = new_evaluator(desc, config, nn_len, backend, (fp16, precision))?;
        evaluators.push(configure_evaluator(
            evaluator,
            config,
            seed_rand,
            expected_concurrent_evals,
        )?);
    }
    Ok((evaluators, using_fp16))
}

/// An evaluator on `backend`, which for TensorRT takes its settings from the config.
fn new_evaluator(
    desc: &ModelDesc,
    config: &Config,
    (nn_x_len, nn_y_len): (usize, usize),
    backend: BackendKind,
    (fp16, precision): (Option<bool>, WeightPrecision),
) -> Result<NNEvaluator, StartError> {
    #[cfg(feature = "tensorrt")]
    if backend == BackendKind::TensorRt {
        return NNEvaluator::new_tensorrt(desc, nn_x_len, nn_y_len, trt_settings(config, fp16)?)
            .map_err(StartError::Model);
    }
    #[cfg(feature = "cuda")]
    if backend == BackendKind::Cuda {
        return NNEvaluator::new_cuda(desc, nn_x_len, nn_y_len, cuda_settings(config, fp16)?)
            .map_err(StartError::Model);
    }
    #[cfg(feature = "opencl")]
    if backend == BackendKind::OpenCl {
        return NNEvaluator::new_opencl(desc, nn_x_len, nn_y_len, &opencl_settings(config, fp16)?)
            .map_err(StartError::Model);
    }
    // Metal Fused keeps its choice of net under the home data directory, as `~/.katago` by
    // default (`metal::autoselect`).
    #[cfg(feature = "metal")]
    if backend == BackendKind::Metal {
        let path = home_data_dir(config).join("metalfused/autoselect.txt");
        return NNEvaluator::new_metal(desc, nn_x_len, nn_y_len, fp16 != Some(false), Some(path))
            .map_err(StartError::Model);
    }
    let _ = fp16;
    // Not a KataGo key: the CPU's Winograd tiles hold the 3×3 weights four times as large,
    // which a device short of memory can turn off (DIFFERENCES.md).
    let winograd = if config.contains("eigenUseWinograd") {
        config.get_bool("eigenUseWinograd")?
    } else {
        true
    };
    NNEvaluator::new_with_winograd(desc, nn_x_len, nn_y_len, backend, precision, winograd)
        .map_err(StartError::Model)
}

/// The settings of KataGo 1.18.1's TensorRT backend: `homeDataDir` (`Setup::
/// loadHomeDataDirOverride`), `requireMaxBoardSize` (`Setup::initializeNNEvaluators`, by
/// default false in the analysis engine) and `trtTransformerNHWC` (`trtbackend.cpp`
/// `createComputeContext`, by default true).
#[cfg(feature = "tensorrt")]
fn trt_settings(
    config: &Config,
    fp16: Option<bool>,
) -> Result<crate::nn::trt::TrtSettings, ConfigError> {
    let flag = |key: &str, default: bool| -> Result<bool, ConfigError> {
        if config.contains(key) {
            config.get_bool(key)
        } else {
            Ok(default)
        }
    };
    let require_exact_nn_len = if config.contains("requireMaxBoardSize0") {
        config.get_bool("requireMaxBoardSize0")?
    } else {
        flag("requireMaxBoardSize", false)?
    };
    Ok(crate::nn::trt::TrtSettings {
        fp16,
        home_data_dir: config
            .get("homeDataDir")
            .filter(|d| !d.is_empty())
            .map(std::path::PathBuf::from),
        require_exact_nn_len,
        transformer_nhwc: flag("trtTransformerNHWC", true)?,
        ..crate::nn::trt::TrtSettings::new()
    })
}

/// The settings of KataGo 1.18.1's CUDA backend: `cudaUseNHWC`, `cudaUse1x1Matmul`,
/// `cudaUseMmaAttention`, `cudaFuseResidualNorm` and `cudaCombineQKV` (`cudaandrocmbackend.inc`
/// `createComputeContext`), `cudaDeviceToUse` and `requireMaxBoardSize`
/// (`Setup::initializeNNEvaluators`, for server thread 0).
#[cfg(feature = "cuda")]
fn cuda_settings(
    config: &Config,
    fp16: Option<bool>,
) -> Result<crate::nn::cuda::CudaSettings, ConfigError> {
    let enabled = |key: &str| -> Result<Option<bool>, ConfigError> {
        if config.contains(key) {
            config.get_enabled(key)
        } else {
            Ok(None)
        }
    };
    let flag = |key: &str, default: bool| -> Result<bool, ConfigError> {
        if config.contains(key) {
            config.get_bool(key)
        } else {
            Ok(default)
        }
    };
    let gpu_idx = ["cudaDeviceToUseThread0", "cudaDeviceToUse"]
        .into_iter()
        .find(|k| config.contains(k))
        .map_or(Ok(-1), |k| config.get_int(k, 0, 1023))?;
    let require_exact_nn_len = if config.contains("requireMaxBoardSize0") {
        config.get_bool("requireMaxBoardSize0")?
    } else {
        flag("requireMaxBoardSize", false)?
    };
    Ok(crate::nn::cuda::CudaSettings {
        fp16,
        nhwc: enabled("cudaUseNHWC")?,
        use_1x1_matmul: enabled("cudaUse1x1Matmul")?,
        use_mma_attention: enabled("cudaUseMmaAttention")?,
        fuse_residual_norm: flag("cudaFuseResidualNorm", true)?,
        combine_qkv: flag("cudaCombineQKV", true)?,
        require_exact_nn_len,
        gpu_idx,
    })
}

/// The settings of KataGo 1.18.1's OpenCL backend: `homeDataDir`, `openclTunerFile`,
/// `openclReTunePerBoardSize` and `openclDeviceToUse` (`Setup::initializeNNEvaluators`, for
/// server thread 0).
#[cfg(feature = "opencl")]
fn opencl_settings(
    config: &Config,
    fp16: Option<bool>,
) -> Result<crate::nn::opencl::OpenClSettings, ConfigError> {
    let gpu_idx = ["openclDeviceToUseThread0", "openclDeviceToUse"]
        .into_iter()
        .find(|k| config.contains(k))
        .map_or(Ok(-1), |k| config.get_int(k, 0, 1023))?;
    let retune_per_board_size = if config.contains("openclReTunePerBoardSize") {
        config.get_bool("openclReTunePerBoardSize")?
    } else {
        false
    };
    Ok(crate::nn::opencl::OpenClSettings {
        fp16,
        home_data_dir: home_data_dir(config),
        tuner_file: config
            .get("openclTunerFile")
            .filter(|f| !f.is_empty())
            .map(PathBuf::from),
        retune_per_board_size,
        gpu_idx,
    })
}

/// `homeDataDir`, where KataGo keeps its data: KataGo 1.18.1 `HomeData::getHomeDataDir`
/// (`~/.katago` on Unix, `KataGoData` in the program's folder on Windows) unless the config
/// names one (`Setup::loadHomeDataDirOverride`).
fn home_data_dir(config: &Config) -> PathBuf {
    if let Some(dir) = config.get("homeDataDir").filter(|d| !d.is_empty()) {
        return PathBuf::from(dir);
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

/// The size of the net's buffers. KataGo 1.18.1 `cpp/program/setup.cpp`
/// `initializeNNEvaluators`, with the analysis engine's default of the largest board.
fn nn_len(config: &Config) -> Result<(usize, usize), ConfigError> {
    let max = MAX_BOARD_LEN as i32;
    let read = |key: &str| -> Result<Option<usize>, ConfigError> {
        Ok(if config.contains(key) {
            Some(config.get_int(key, 2, max)? as usize)
        } else {
            None
        })
    };
    let x = match read("maxBoardXSizeForNNBuffer")? {
        Some(x) => x,
        None => read("maxBoardSizeForNNBuffer")?.unwrap_or(MAX_BOARD_LEN),
    };
    let y = match read("maxBoardYSizeForNNBuffer")? {
        Some(y) => y,
        None => read("maxBoardSizeForNNBuffer")?.unwrap_or(MAX_BOARD_LEN),
    };
    Ok((x, y))
}

/// The startup warnings of KataGo `MainCmds::analysis`: a human model without SGF metadata,
/// `Setup::maybeWarnHumanSLParams` for the config's parameters, and a human model without
/// `humanSLProfile`. The check of unused config keys is not ported (see DIFFERENCES.md).
fn startup_warnings(analyzer: &Analyzer, has_human_model: bool) -> Vec<String> {
    let mut warnings = Vec::new();
    let human_uses_metadata = analyzer
        .human_evaluator
        .as_ref()
        .map(NNEvaluator::requires_sgf_metadata);
    if human_uses_metadata == Some(false) {
        warnings.push(
            "WARNING: Human model was not trained from SGF metadata to vary by rank! Did you \
             pass the wrong model for -human-model?\n"
                .to_owned(),
        );
    }
    if let Some(w) = analyzer.human_sl_params_warning(&analyzer.default_params) {
        warnings.push(w.trim_end().to_owned());
    }
    if has_human_model
        && !analyzer.config.contains("humanSLProfile")
        && human_uses_metadata == Some(true)
    {
        warnings.push(
            "Warning: Provided -human-model but humanSLProfile is not yet set. The human SL \
             model will only be used on queries that provide humanSLProfile in \
             overrideSettings."
                .to_owned(),
        );
    }
    warnings
}

/// Sets an evaluator's cache and symmetries from the config. KataGo
/// `Setup::initializeNNEvaluators`, which takes a seed from `seed_rand` when the config gives
/// none.
fn configure_evaluator(
    mut evaluator: NNEvaluator,
    config: &Config,
    seed_rand: &mut Rand,
    expected_concurrent_evals: i32,
) -> Result<NNEvaluator, StartError> {
    // The analysis engine's default is 2^23 slots.
    let cache_size = if config.contains("nnCacheSizePowerOfTwo") {
        config.get_int("nnCacheSizePowerOfTwo", -1, 48)?
    } else {
        23
    };
    evaluator.set_cache_size_power_of_two(cache_size);
    let randomize = if config.contains("nnRandomize") {
        config.get_bool("nnRandomize")?
    } else {
        true
    };
    let rand_seed = match config.get("nnRandSeed") {
        Some(seed) => seed.to_owned(),
        None => seed_rand.next_u64().to_string(),
    };
    evaluator.set_randomize(randomize.then_some(rand_seed.as_str()));
    configure_servers(&mut evaluator, config, expected_concurrent_evals)?;
    Ok(evaluator)
}

/// An evaluator for the `benchmark` action, for up to `max_threads` search threads, of a net the
/// size of the benchmark's board. KataGo's `benchmark` (`createNNEval`) ignores `nnMaxBatchSize`
/// and sizes the batch from the threads (`MaxBatchSizeRequest::fromConcurrency`), makes the net
/// the size of its game's board (`sgf.xSize`, `sgf.ySize`), and without `requireMaxBoardSize` in
/// the config requires every board to fill the net (`defaultRequireExactNNLen = true`), which
/// lets TensorRT and CUDA build the net without the board mask.
fn benchmark_evaluator(
    config: &Config,
    desc: &ModelDesc,
    board_size: usize,
    backend: BackendKind,
    max_threads: i32,
) -> Result<NNEvaluator, StartError> {
    let mut config = config.clone();
    let batch = 8.max((max_threads.saturating_add(3) / 4).saturating_mul(4));
    config.apply_override_arg(&format!("nnMaxBatchSize={batch}"))?;
    if !config.contains("requireMaxBoardSize") {
        config.apply_override_arg("requireMaxBoardSize=true")?;
    }
    let nn_len = (board_size, board_size);
    let fp16 = fp16_mode(&config, backend_prefix(backend))?;
    let evaluator = new_evaluator(
        desc,
        &config,
        nn_len,
        backend,
        (fp16, precision(backend, fp16)),
    )?;
    let mut rand = Rand::from_u64_seed(entropy_seed());
    configure_evaluator(evaluator, &config, &mut rand, max_threads)
}

/// The server threads and batch size of an evaluator. KataGo `Setup::initializeNNEvaluator`
/// in `cpp/program/setup.cpp`: its Eigen backend evaluates on `numEigenThreadsPerModel` server
/// threads (by default as many as the evaluations expected at once, up to the number of
/// cores) with a batch size of 2 (1 here, [`CPU_MAX_BATCH_SIZE`]); its GPU backends batch on `numNNServerThreadsPerModel`
/// threads (1 by default) up to `nnMaxBatchSize` (by default the expected concurrent
/// evaluations rounded up to a multiple of 4, at least 8).
fn configure_servers(
    evaluator: &mut NNEvaluator,
    config: &Config,
    expected_concurrent_evals: i32,
) -> Result<(), StartError> {
    let to_usize = |v: i32| usize::try_from(v).unwrap_or(1).max(1);
    if evaluator.batch_policy() == BatchPolicy::CpuLocal {
        let servers = if config.contains("numEigenThreadsPerModel") {
            config.get_int("numEigenThreadsPerModel", 1, 1024)?
        } else {
            default_eigen_threads(expected_concurrent_evals)
        };
        return evaluator
            .start_servers(to_usize(servers), CPU_MAX_BATCH_SIZE)
            .map_err(StartError::Thread);
    }
    let threads = if config.contains("numNNServerThreadsPerModel") {
        config.get_int("numNNServerThreadsPerModel", 1, 1024)?
    } else {
        1
    };
    let max_batch_size = if config.contains("nnMaxBatchSize") {
        config.get_int("nnMaxBatchSize", 1, 65536)?
    } else {
        8.max((expected_concurrent_evals.saturating_add(3) / 4).saturating_mul(4))
    };
    evaluator
        .prepare(to_usize(max_batch_size))
        .map_err(|e| StartError::Model(e.into()))?;
    evaluator
        .start_servers(to_usize(threads), to_usize(max_batch_size))
        .map_err(StartError::Thread)
}

/// The CPU backend's server threads when the config does not say: the expected concurrent
/// evaluations, up to the cores. KataGo `Setup::computeDefaultEigenBackendThreads`.
pub(crate) fn default_eigen_threads(expected_concurrent_evals: i32) -> i32 {
    let cores = std::thread::available_parallelism().map_or(8, usize::from);
    expected_concurrent_evals.min(i32::try_from(cores).unwrap_or(i32::MAX))
}

/// A seed that differs between runs, for KataGo's `Rand()` without a seed (`Rand::init`,
/// which mixes clocks and a counter).
pub(crate) fn entropy_seed() -> u64 {
    use std::hash::{BuildHasher, Hasher};
    let mut hasher = std::collections::hash_map::RandomState::new().build_hasher();
    let now = std::time::SystemTime::now()
        .duration_since(std::time::UNIX_EPOCH)
        .map_or(0, |d| d.as_nanos());
    hasher.write_u128(now);
    hasher.finish()
}

/// Reads the config files and overrides as KataGo 1.18.1 `KataGoCommandLine::getConfig` and
/// `MainCmds::analysis` do.
fn read_config(args: &EngineArgs) -> Result<Config, StartError> {
    let (first, rest) = args
        .configs
        .split_first()
        .ok_or(StartError::MissingConfig)?;
    let mut config = Config::from_file(first)?;
    for path in rest {
        config.override_from_file(path)?;
    }
    for overrides in &args.override_configs {
        config.apply_override_arg(overrides)?;
    }
    config.apply_alias("numSearchThreadsPerAnalysisThread", "numSearchThreads")?;
    if let Some(dir) = &args.home_data_dir {
        config.set("homeDataDir", &dir.to_string_lossy());
    }
    Ok(config)
}
