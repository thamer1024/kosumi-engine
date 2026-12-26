//! Evaluating a position: inputs, the net and KataGo's postprocessing into probabilities.
//!
//! KataGo 1.18.1 `cpp/neuralnet/nneval.cpp` `NNEvaluator::evaluate` and
//! `cpp/neuralnet/eigenbackend.cpp` `NeuralNet::getOutput`, for one position at a time and
//! without the cache.

use std::fmt;
use std::path::Path;
use std::sync::atomic::{AtomicU64, Ordering};
use std::sync::{Arc, OnceLock};

pub use super::backend::BackendKind;
use super::backend::{
    BackendError, BatchPolicy, ComputeContext, ContextParams, LoadedModel, ModelHeader, NetInput,
    NetOutput,
};
use super::batcher::{Batcher, SymmetryChoice, Warmup};
use super::cache::NNCache;
pub use super::compute::WeightPrecision;
use super::compute::{CpuModel, LayerOptions};
use super::desc::ModelDesc;
use super::inputs::{
    MiscNNInputParams, NUM_FEATURES_GLOBAL_V7, NUM_FEATURES_SPATIAL_V7, fill_row_v7, nn_hash,
    pos_to_loc,
};
use super::sgfmetadata::SgfMetadata;
use super::symmetry::copy_outputs_with_symmetry;
use crate::game::board::{Board, Player};
use crate::game::history::{BoardHistory, BoardHistoryModes};
use crate::game::rules::{KoRule, Rules, ScoringRule};

pub use super::desc::ModelError;

/// An evaluation that could not be done, with KataGo's message.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct EvalError(pub String);

impl fmt::Display for EvalError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for EvalError {}

/// The result of one evaluation, from white's view. KataGo `NNOutput`.
#[derive(Debug, Clone, PartialEq)]
pub struct NNOutput {
    /// Width of the net.
    pub nn_x_len: usize,
    /// Height of the net.
    pub nn_y_len: usize,
    /// Probability of each position (see [`super::inputs::xy_to_pos`]) and pass last; -1 for an
    /// illegal move or a point off the board.
    pub policy_probs: Vec<f32>,
    /// Probability that white wins.
    pub white_win_prob: f32,
    /// Probability that white loses.
    pub white_loss_prob: f32,
    /// Probability of no result.
    pub white_no_result_prob: f32,
    /// Expected score of white in selfplay.
    pub white_score_mean: f32,
    /// Expected square of that score.
    pub white_score_mean_sq: f32,
    /// Points white is ahead by.
    pub white_lead: f32,
    /// Guess of the moves left until the result is clear, -1 for models before version 9.
    pub var_time_left: f32,
    /// Predicted error of the winloss value, -1 for models before version 9.
    pub shortterm_winloss_error: f32,
    /// Predicted error of the score, -1 for models before version 9.
    pub shortterm_score_error: f32,
    /// White's ownership of each position, from -1 to 1, if asked for.
    pub white_owner_map: Option<Vec<f32>>,
    /// The policy optimism used.
    pub policy_optimism_used: f32,
    /// The policy with the root's temperature or noise, if the search added any. KataGo
    /// `NNOutput::noisedPolicyProbs`.
    pub noised_policy_probs: Option<Vec<f32>>,
}

/// A loaded model that evaluates positions, on the server threads of its backend. KataGo
/// `NNEvaluator`.
pub struct NNEvaluator {
    context: Arc<dyn ComputeContext>,
    /// The server threads, which [`Self::start_servers`] or the first evaluation starts.
    batcher: OnceLock<Result<Batcher, BackendError>>,
    /// The model as the backend runs it.
    model: ModelHeader,
    nn_x_len: usize,
    nn_y_len: usize,
    cache: Option<NNCache>,
    /// How the symmetry of evaluations that do not give one is chosen.
    symmetry: SymmetryChoice,
    /// KataGo `numServerThreadsEverSpawned`, which seeds each new server thread.
    servers_ever_spawned: AtomicU64,
    /// KataGo `warmupForTiming`.
    warmup_for_timing: bool,
    /// The positions the net computed, for KataGo `NNEvaluator::numRowsProcessed`.
    rows: AtomicU64,
}

impl fmt::Debug for NNEvaluator {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.debug_struct("NNEvaluator")
            .field("model_name", &self.model.name)
            .finish_non_exhaustive()
    }
}

/// KataGo `softPlus` in `nneval.cpp`.
fn soft_plus(x: f64) -> f64 {
    if x > 40.0 { x } else { (1.0 + x.exp()).ln() }
}

/// The value outputs of the net before postprocessing, from the view of the player to move.
struct RawValues {
    win: f32,
    loss: f32,
    no_result: f32,
    score_mean: f32,
    score_stdev: f32,
    lead: f32,
    var_time_left: f32,
    shortterm_winloss_error: f32,
    shortterm_score_error: f32,
}

impl NNOutput {
    /// The policy the search uses. KataGo `NNOutput::getPolicyProbsMaybeNoised`.
    #[must_use]
    pub fn get_policy_probs_maybe_noised(&self) -> &[f32] {
        self.noised_policy_probs
            .as_deref()
            .unwrap_or(&self.policy_probs)
    }

    /// The mean of evaluations of one position in several symmetries. KataGo
    /// `NNOutput::NNOutput(const vector<shared_ptr<NNOutput>>&)`: sums in `f32`, ownership
    /// over those that have it, and the first policy if the outputs disagree on which moves
    /// are legal.
    ///
    /// # Panics
    ///
    /// `outputs` is empty.
    #[must_use]
    pub fn average(outputs: &[Self]) -> Self {
        let first = outputs.first().expect("at least one output to average");
        #[expect(clippy::cast_precision_loss, reason = "KataGo's (float)len, at most 8")]
        let len = outputs.len() as f32;
        let mean = |f: fn(&Self) -> f32| outputs.iter().map(f).fold(0.0f32, |a, b| a + b) / len;
        let owners: Vec<&Vec<f32>> = outputs
            .iter()
            .filter_map(|o| o.white_owner_map.as_ref())
            .collect();
        let white_owner_map = (!owners.is_empty()).then(|| {
            #[expect(clippy::cast_precision_loss, reason = "at most 8")]
            let count = owners.len() as f32;
            let mut sum = vec![0.0f32; first.nn_x_len * first.nn_y_len];
            for owner in &owners {
                for (s, v) in sum.iter_mut().zip(owner.iter()) {
                    *s += v;
                }
            }
            sum.iter_mut().for_each(|s| *s /= count);
            sum
        });
        let mismatch = outputs[1..].iter().any(|o| {
            o.policy_probs
                .iter()
                .zip(&first.policy_probs)
                .any(|(a, b)| (*a < 0.0) != (*b < 0.0))
        });
        let policy_probs = if mismatch {
            first.policy_probs.clone()
        } else {
            let mut sum = vec![0.0f32; first.policy_probs.len()];
            for o in outputs {
                for (s, v) in sum.iter_mut().zip(&o.policy_probs) {
                    *s += v;
                }
            }
            sum.iter_mut().for_each(|s| *s /= len);
            sum
        };
        #[expect(clippy::float_cmp, reason = "KataGo compares the optimisms exactly")]
        let optimisms_match = outputs
            .iter()
            .all(|o| o.policy_optimism_used == first.policy_optimism_used);
        let policy_optimism_used = if optimisms_match {
            first.policy_optimism_used
        } else {
            outputs
                .iter()
                .fold(0.0f32, |a, o| a + o.policy_optimism_used / len)
        };
        Self {
            nn_x_len: first.nn_x_len,
            nn_y_len: first.nn_y_len,
            policy_probs,
            white_win_prob: mean(|o| o.white_win_prob),
            white_loss_prob: mean(|o| o.white_loss_prob),
            white_no_result_prob: mean(|o| o.white_no_result_prob),
            white_score_mean: mean(|o| o.white_score_mean),
            white_score_mean_sq: mean(|o| o.white_score_mean_sq),
            white_lead: mean(|o| o.white_lead),
            var_time_left: mean(|o| o.var_time_left),
            shortterm_winloss_error: mean(|o| o.shortterm_winloss_error),
            shortterm_score_error: mean(|o| o.shortterm_score_error),
            white_owner_map,
            policy_optimism_used,
            noised_policy_probs: None,
        }
    }
}

impl NNEvaluator {
    /// Loads a model to run on a net of `nn_x_len × nn_y_len`, the largest board it takes.
    ///
    /// # Errors
    ///
    /// The model cannot be read or is not one this engine runs.
    pub fn load(path: &Path, nn_x_len: usize, nn_y_len: usize) -> Result<Self, ModelError> {
        Self::load_with_precision(path, nn_x_len, nn_y_len, WeightPrecision::F32)
    }

    /// [`Self::load`], holding the weights in `precision`.
    ///
    /// # Errors
    ///
    /// As [`Self::load`].
    pub fn load_with_precision(
        path: &Path,
        nn_x_len: usize,
        nn_y_len: usize,
        precision: WeightPrecision,
    ) -> Result<Self, ModelError> {
        Self::load_on(path, nn_x_len, nn_y_len, BackendKind::Cpu, precision)
    }

    /// [`Self::load`], running the net on `backend`, with the weights in `precision` on the
    /// CPU (a GPU backend holds them in f32).
    ///
    /// # Errors
    ///
    /// As [`Self::load`], or the backend could not be started, such as when there is no GPU.
    pub fn load_on(
        path: &Path,
        nn_x_len: usize,
        nn_y_len: usize,
        backend: BackendKind,
        precision: WeightPrecision,
    ) -> Result<Self, ModelError> {
        Self::new(
            &ModelDesc::load(path)?,
            nn_x_len,
            nn_y_len,
            backend,
            precision,
        )
    }

    pub(crate) fn new(
        desc: &ModelDesc,
        nn_x_len: usize,
        nn_y_len: usize,
        backend: BackendKind,
        precision: WeightPrecision,
    ) -> Result<Self, ModelError> {
        Self::new_with_winograd(desc, nn_x_len, nn_y_len, backend, precision, true)
    }

    /// As [`Self::load_on`], keeping TensorRT's engines and OpenCL's tune files under
    /// `home_data_dir` (KataGo's `homeDataDir`) instead of the default directory, which on
    /// Unix is `~/.katago`. For tools that must not write outside their folder.
    ///
    /// # Errors
    ///
    /// As [`Self::load_on`].
    pub fn load_on_in(
        path: &Path,
        nn_x_len: usize,
        nn_y_len: usize,
        backend: BackendKind,
        precision: WeightPrecision,
        home_data_dir: &Path,
    ) -> Result<Self, ModelError> {
        let desc = ModelDesc::load(path)?;
        let _ = home_data_dir;
        #[cfg(feature = "tensorrt")]
        if backend == BackendKind::TensorRt {
            let settings = super::trt::TrtSettings {
                fp16: Some(precision == WeightPrecision::F16),
                home_data_dir: Some(home_data_dir.to_path_buf()),
                ..super::trt::TrtSettings::new()
            };
            return Self::new_tensorrt(desc, nn_x_len, nn_y_len, settings);
        }
        #[cfg(feature = "opencl")]
        if backend == BackendKind::OpenCl {
            let settings = super::opencl::OpenClSettings {
                home_data_dir: home_data_dir.to_path_buf(),
                ..super::opencl::OpenClSettings::new(precision == WeightPrecision::F16)
            };
            return Self::new_opencl(desc, nn_x_len, nn_y_len, settings);
        }
        Self::new(&desc, nn_x_len, nn_y_len, backend, precision)
    }

    /// As [`Self::new`], with the CPU computing 3×3 and 5×5 convolutions with Winograd
    /// tiles or, when `winograd` is false, with image patches (`eigenUseWinograd`).
    pub(crate) fn new_with_winograd(
        desc: &ModelDesc,
        nn_x_len: usize,
        nn_y_len: usize,
        backend: BackendKind,
        precision: WeightPrecision,
        winograd: bool,
    ) -> Result<Self, ModelError> {
        if backend == BackendKind::Auto {
            let order = BackendKind::auto_order();
            let mut last = None;
            for kind in order {
                let attempt = kind
                    .check_auto_device(-1)
                    .map_err(|e| ModelError(e.0))
                    .and_then(|()| {
                        Self::new_with_winograd(desc, nn_x_len, nn_y_len, kind, precision, winograd)
                    });
                match attempt {
                    Ok(e) => return Ok(e),
                    Err(e) => last = Some(e),
                }
            }
            return Err(last.unwrap_or_else(|| ModelError("no backend".to_owned())));
        }
        #[cfg(feature = "tensorrt")]
        if backend == BackendKind::TensorRt {
            let settings = super::trt::TrtSettings {
                fp16: Some(precision == WeightPrecision::F16),
                ..super::trt::TrtSettings::new()
            };
            return Self::new_tensorrt(desc.clone(), nn_x_len, nn_y_len, settings);
        }
        #[cfg(feature = "metal")]
        if backend == BackendKind::Metal {
            // Without a config there is no `nnMaxBatchSize`, so KataGo 1.19.0 pads.
            return Self::new_metal(
                desc,
                nn_x_len,
                nn_y_len,
                precision == WeightPrecision::F16,
                super::metal::PadBatch::Fixed,
                None,
                super::metal::NeuralEngineUse::default(),
            );
        }
        #[cfg(feature = "cuda")]
        if backend == BackendKind::Cuda {
            return Self::new_cuda(
                desc.clone(),
                nn_x_len,
                nn_y_len,
                super::cuda::CudaSettings::new(Some(precision == WeightPrecision::F16)),
            );
        }
        #[cfg(feature = "opencl")]
        if backend == BackendKind::OpenCl {
            return Self::new_opencl(
                desc.clone(),
                nn_x_len,
                nn_y_len,
                super::opencl::OpenClSettings::new(precision == WeightPrecision::F16),
            );
        }
        #[cfg(feature = "wgpu")]
        if backend == BackendKind::Wgpu {
            let model = super::gpu::net::WgpuModel {
                desc,
                fp16: precision == WeightPrecision::F16,
            };
            return Self::with_model(&model, nn_x_len, nn_y_len);
        }
        debug_assert_eq!(backend, BackendKind::Cpu, "the others are handled above");
        let options = LayerOptions {
            precision,
            winograd,
        };
        Self::with_model(&CpuModel { desc, options }, nn_x_len, nn_y_len)
    }

    /// An evaluator on TensorRT. As KataGo's TensorRT backend, it applies scale 8 to the model
    /// first where that keeps the net the same (`ModelDesc::applyScale8ToReduceActivations`),
    /// which also scales the decoding of the outputs.
    ///
    /// # Errors
    ///
    /// As [`Self::load`], or TensorRT or the GPU could not be started.
    #[cfg(feature = "tensorrt")]
    pub(crate) fn new_tensorrt(
        desc: ModelDesc,
        nn_x_len: usize,
        nn_y_len: usize,
        settings: super::trt::TrtSettings,
    ) -> Result<Self, ModelError> {
        let model = super::trt::TrtModel::new(desc, settings)?;
        Self::with_model(&model, nn_x_len, nn_y_len)
    }

    /// An evaluator on KataGo's OpenCL backend, to which scale 8 is applied as KataGo's
    /// `LoadedModel` does.
    ///
    /// # Errors
    ///
    /// As [`Self::load`], or OpenCL could not be started.
    #[cfg(feature = "opencl")]
    pub(crate) fn new_opencl(
        desc: ModelDesc,
        nn_x_len: usize,
        nn_y_len: usize,
        settings: super::opencl::OpenClSettings,
    ) -> Result<Self, ModelError> {
        let model = super::opencl::OpenClModel::new(desc, settings)?;
        Self::with_model(&model, nn_x_len, nn_y_len)
    }

    /// An evaluator on KataGo's CUDA backend, to which scale 8 is applied as KataGo's
    /// `LoadedModel` does.
    ///
    /// # Errors
    ///
    /// As [`Self::load`], or CUDA could not be started.
    #[cfg(feature = "cuda")]
    pub(crate) fn new_cuda(
        desc: ModelDesc,
        nn_x_len: usize,
        nn_y_len: usize,
        settings: super::cuda::CudaSettings,
    ) -> Result<Self, ModelError> {
        let model = super::cuda::CudaModel::new(desc, settings)?;
        Self::with_model(&model, nn_x_len, nn_y_len)
    }

    /// An evaluator on Metal: Metal Fused in fp16 when `fp16`, KataGo's MPSGraph net in f32,
    /// or the faster of both (`metal::metal_backend`); where neither runs, wgpu in f32 (on Metal
    /// on Apple's systems), whose device names why (DIFFERENCES.md). The choice between both is
    /// saved in `autoselect_path`, by default `~/.katago/metalfused/autoselect.txt`. A
    /// convolutional net runs on the Neural Engine where `neural_engine`'s folder, or else
    /// `KOSUMI_COREML_DIR`, holds it compiled for Core ML (`metal::coreml`), or on the devices
    /// `neural_engine` names for each server thread. KataGo's
    /// net runs its batches padded to the max batch size if `pad` says so.
    ///
    /// # Errors
    ///
    /// As [`Self::load`], or no GPU could be started.
    #[cfg(feature = "metal")]
    pub(crate) fn new_metal(
        desc: &ModelDesc,
        nn_x_len: usize,
        nn_y_len: usize,
        fp16: bool,
        pad: super::metal::PadBatch,
        autoselect_path: Option<std::path::PathBuf>,
        neural_engine: super::metal::NeuralEngineUse,
    ) -> Result<Self, ModelError> {
        let model = super::metal::MetalModel {
            desc,
            fp16,
            autoselect_path: autoselect_path.unwrap_or_else(super::metal::autoselect::default_path),
            pad,
            neural_engine,
        };
        Self::with_model(&model, nn_x_len, nn_y_len)
    }

    /// A model whose header alone is at hand, on the Neural Engine from the model compiled for
    /// Core ML (`net_header`, not in KataGo).
    ///
    /// # Errors
    ///
    /// The model's inputs are not this engine's, or the Neural Engine cannot run it
    /// (`metal::header_only`).
    #[cfg(feature = "metal")]
    pub(crate) fn new_on_neural_engine(
        header: &super::net_header::NetHeader,
        nn_x_len: usize,
        nn_y_len: usize,
        neural_engine: &super::metal::NeuralEngineUse,
    ) -> Result<Self, ModelError> {
        if header.num_input_channels != NUM_FEATURES_SPATIAL_V7
            || header.num_input_global_channels != NUM_FEATURES_GLOBAL_V7
        {
            return Err(ModelError(format!(
                "{}: this engine takes models with {NUM_FEATURES_SPATIAL_V7} spatial and {NUM_FEATURES_GLOBAL_V7} global inputs",
                header.model.name
            )));
        }
        let context = super::metal::header_only(header, nn_x_len, nn_y_len, neural_engine)?;
        Ok(Self::on_context(context, nn_x_len, nn_y_len))
    }

    /// Loads a model to run on TensorRT with `settings`.
    ///
    /// # Errors
    ///
    /// As [`Self::new_tensorrt`].
    #[cfg(feature = "tensorrt")]
    pub fn load_tensorrt(
        path: &Path,
        nn_x_len: usize,
        nn_y_len: usize,
        settings: super::trt::TrtSettings,
    ) -> Result<Self, ModelError> {
        Self::new_tensorrt(ModelDesc::load(path)?, nn_x_len, nn_y_len, settings)
    }

    /// Opens `model`'s device for nets of `nn_x_len × nn_y_len`. KataGo
    /// `NNEvaluator::NNEvaluator`, which reads the description after making the context, since
    /// that may change it.
    fn with_model(
        model: &dyn LoadedModel,
        nn_x_len: usize,
        nn_y_len: usize,
    ) -> Result<Self, ModelError> {
        let desc = model.desc();
        if desc.num_input_channels as usize != NUM_FEATURES_SPATIAL_V7
            || desc.num_input_global_channels as usize != NUM_FEATURES_GLOBAL_V7
        {
            return Err(ModelError(format!(
                "{}: this engine takes models with {NUM_FEATURES_SPATIAL_V7} spatial and {NUM_FEATURES_GLOBAL_V7} global inputs",
                desc.name
            )));
        }
        let context = model.create_context(&ContextParams {
            nn_x_len,
            nn_y_len,
            log: Arc::new(|line| crate::messages::note(line)),
        })?;
        Ok(Self::on_context(context, nn_x_len, nn_y_len))
    }

    /// An evaluator on an opened device.
    pub(super) fn on_context(
        context: Arc<dyn ComputeContext>,
        nn_x_len: usize,
        nn_y_len: usize,
    ) -> Self {
        Self {
            model: context.model_header().clone(),
            context,
            batcher: OnceLock::new(),
            nn_x_len,
            nn_y_len,
            cache: None,
            symmetry: SymmetryChoice {
                do_randomize: false,
                default_symmetry: 0,
                rand_seed: String::new(),
            },
            servers_ever_spawned: AtomicU64::new(0),
            warmup_for_timing: false,
            rows: AtomicU64::new(0),
        }
    }

    /// Keeps evaluations in a cache of `2^size_power_of_two` slots, or none for a negative
    /// size. KataGo's `nnCacheSizePowerOfTwo`.
    pub fn set_cache_size_power_of_two(&mut self, size_power_of_two: i32) {
        self.cache = u32::try_from(size_power_of_two).ok().map(NNCache::new);
    }

    /// How the backend wants its evaluations batched.
    pub(crate) fn batch_policy(&self) -> BatchPolicy {
        self.context.batch_policy()
    }

    /// The server threads to run when the config does not say: 1 as KataGo, 2 on the Neural
    /// Engine ([`ComputeContext::default_server_threads`]).
    pub(crate) fn default_server_threads(&self) -> usize {
        self.context.default_server_threads()
    }

    /// The backend's name, such as `"CPU"`.
    pub(crate) fn backend_name(&self) -> &'static str {
        self.context.name()
    }

    /// The device the net runs on, as the engine reports it at startup.
    #[must_use]
    pub fn device(&self) -> String {
        self.context.device()
    }

    /// The most positions one batch takes, once [`Self::start_servers`] has run.
    pub(crate) fn max_batch_size(&self) -> Option<usize> {
        self.servers().map(Batcher::max_batch_size)
    }

    /// The positions the net computed and the batches it ran them in, since the last
    /// [`Self::clear_stats`]. KataGo `NNEvaluator::numRowsProcessed` and
    /// `numBatchesProcessed`.
    pub fn stats(&self) -> (u64, u64) {
        let rows = self.rows.load(Ordering::Relaxed);
        let batches = self.servers().map_or(0, Batcher::batches);
        (rows, batches)
    }

    /// Starts counting again. KataGo `NNEvaluator::clearStats`.
    pub(crate) fn clear_stats(&self) {
        self.rows.store(0, Ordering::Relaxed);
        if let Some(b) = self.servers() {
            b.clear_batches();
        }
    }

    /// Evaluates through `num_threads` server threads that gather up to `max_batch_size`
    /// waiting positions into each batch, stopping the ones running before, and returns when
    /// each has readied the device for its batches (TensorRT builds its engine then). KataGo
    /// `NNEvaluator::killServerThreads`, `setNumThreads` and `spawnServerThreads`; the Eigen
    /// backend's batch size is 2 (`Setup::initializeNNEvaluator`; the engine uses 1,
    /// `engine::CPU_MAX_BATCH_SIZE`).
    ///
    /// An evaluator on which this was not called starts one thread for batches of 1 at its
    /// first evaluation.
    ///
    /// # Errors
    ///
    /// A thread could not be started, or could not ready the device.
    pub fn start_servers(
        &mut self,
        num_threads: usize,
        max_batch_size: usize,
    ) -> Result<(), BackendError> {
        // The old threads free their handles before the new ones take the device's memory.
        self.batcher = OnceLock::new();
        self.batcher = OnceLock::from(Ok(self.spawn_servers(num_threads, max_batch_size)?));
        Ok(())
    }

    /// KataGo `NNEvaluator::spawnServerThreads`.
    fn spawn_servers(
        &self,
        num_threads: usize,
        max_batch_size: usize,
    ) -> Result<Batcher, BackendError> {
        let spawned = u64::try_from(num_threads).unwrap_or(u64::MAX);
        let first = self
            .servers_ever_spawned
            .fetch_add(spawned, Ordering::Relaxed);
        Batcher::start(
            Arc::clone(&self.context),
            num_threads,
            max_batch_size,
            &self.symmetry,
            first,
            self.warmup()?,
        )
    }

    /// Whether the server threads started from now on run the fuller warmup a backend asks for
    /// before its speed is measured. KataGo 1.19.0 `NNEvaluator::setWarmupForTiming`.
    pub(crate) fn set_warmup_for_timing(&mut self, for_timing: bool) {
        self.warmup_for_timing = for_timing;
    }

    /// The empty board that readies each handle. KataGo 1.19.0
    /// `NNEvaluator::maybeWarmupComputeHandle`.
    fn warmup(&self) -> Result<Warmup, BackendError> {
        let (x_len, y_len) = (self.nn_x_len, self.nn_y_len);
        let board = Board::new(x_len, y_len).map_err(|e| BackendError(e.to_string()))?;
        let modes = BoardHistoryModes {
            always_compute_pass_alive_under_suicide_rules: self
                .model
                .prefer_pass_alive_under_suicide_rules,
            exclude_territory_adjacent_to_atari: self
                .model
                .prefer_exclude_territory_adjacent_to_atari,
        };
        let rules = Rules::tromp_taylorish();
        let hist = BoardHistory::new(&board, Player::Black, rules, 0, modes);
        let mut spatial = vec![0.0; x_len * y_len * NUM_FEATURES_SPATIAL_V7];
        let mut global = vec![0.0; NUM_FEATURES_GLOBAL_V7];
        fill_row_v7(
            &board,
            &hist,
            Player::Black,
            &MiscNNInputParams::default(),
            x_len,
            y_len,
            true,
            &mut spatial,
            &mut global,
        );
        let meta = (self.model.num_input_meta_channels > 0).then(|| {
            let mut row = vec![0.0; self.model.num_input_meta_channels];
            let profile = SgfMetadata::dummy_warmup_profile();
            profile.fill_row(&mut row, Player::Black, x_len * y_len);
            row
        });
        Ok(Warmup {
            x_len,
            y_len,
            spatial,
            global,
            meta,
            for_timing: self.warmup_for_timing,
        })
    }

    /// The server threads, if they run.
    fn servers(&self) -> Option<&Batcher> {
        self.batcher.get().and_then(|started| started.as_ref().ok())
    }

    /// Whether any server thread's net computes in fp16; false before they run. KataGo
    /// `NNEvaluator::isAnyThreadUsingFP16`.
    #[must_use]
    pub fn is_any_thread_using_fp16(&self) -> bool {
        self.servers().is_some_and(Batcher::is_any_using_fp16)
    }

    /// Evaluates with a random symmetry, drawn from each server thread's generator seeded
    /// from `rand_seed` (KataGo `randSeed + ":NNEvalServerThread:" + index`), when no symmetry
    /// is given; with `None`, with symmetry 0. KataGo's `nnRandomize` and `nnRandSeed`.
    /// Running server threads keep their generators and change how they choose, as KataGo's
    /// `setDoRandomize`.
    pub fn set_randomize(&mut self, rand_seed: Option<&str>) {
        self.symmetry = SymmetryChoice {
            do_randomize: rand_seed.is_some(),
            default_symmetry: 0,
            rand_seed: rand_seed.unwrap_or_default().to_owned(),
        };
        if let Some(b) = self.servers() {
            b.set_symmetry_choice(self.symmetry.do_randomize, self.symmetry.default_symmetry);
        }
    }

    /// Empties the cache. KataGo `NNEvaluator::clearCache`.
    pub fn clear_cache(&self) {
        if let Some(cache) = &self.cache {
            cache.clear();
        }
    }

    /// The model's internal name.
    #[must_use]
    pub fn model_name(&self) -> &str {
        &self.model.name
    }

    /// The model's format version.
    #[must_use]
    pub fn model_version(&self) -> i32 {
        self.model.model_version
    }

    /// Whether the model reports short-term errors. KataGo `NNEvaluator::supportsShorttermError`.
    #[must_use]
    pub fn supports_shortterm_error(&self) -> bool {
        self.model.model_version >= 9
    }

    /// KataGo `NNEvaluator::modelPreferPassAliveUnderSuicideRules`.
    #[must_use]
    pub fn prefer_pass_alive_under_suicide_rules(&self) -> bool {
        self.model.prefer_pass_alive_under_suicide_rules
    }

    /// KataGo `NNEvaluator::modelPreferExcludeTerritoryAdjacentToAtari`.
    #[must_use]
    pub fn prefer_exclude_territory_adjacent_to_atari(&self) -> bool {
        self.model.prefer_exclude_territory_adjacent_to_atari
    }

    /// Width and height of the net.
    #[must_use]
    pub fn nn_len(&self) -> (usize, usize) {
        (self.nn_x_len, self.nn_y_len)
    }

    /// Whether the model needs SGF metadata inputs (a human model).
    #[must_use]
    pub fn requires_sgf_metadata(&self) -> bool {
        self.model.num_input_meta_channels > 0
    }

    /// Waits for the next batch being run to finish, if any evaluation is under way. KataGo
    /// `NNEvaluator::waitForNextNNEvalIfAny`, which a search thread calls at a finished game
    /// so that it does not run far ahead of the threads waiting on the net. Before the server
    /// threads run, returns at once.
    pub fn wait_for_next_nn_eval_if_any(&self) {
        if let Some(b) = self.servers() {
            b.wait_for_next_nn_eval_if_any();
        }
    }

    /// Evaluates a position, or takes its evaluation from the cache. A symmetry that is not
    /// given is symmetry 0, KataGo's default without randomizing. KataGo
    /// `NNEvaluator::evaluate`. The cache's key leaves out the history except for ko bans, so
    /// a position reached by another order of moves can get that order's evaluation, as in
    /// KataGo.
    ///
    /// # Errors
    ///
    /// The board is larger than the net, metadata is missing or uninitialized for a human
    /// model (where KataGo stops with a fatal error), or the net
    /// gives a value that is not finite, with KataGo's message.
    pub fn evaluate(
        &self,
        board: &Board,
        hist: &BoardHistory,
        next_player: Player,
        sgf_meta: Option<&SgfMetadata>,
        params: &MiscNNInputParams,
        include_owner_map: bool,
    ) -> Result<NNOutput, EvalError> {
        self.evaluate_maybe_cached(
            board,
            hist,
            next_player,
            sgf_meta,
            params,
            include_owner_map,
            false,
        )
    }

    /// Evaluates a position without looking in the cache, and stores the result in it.
    /// KataGo `NNEvaluator::evaluate` with `skipCache`.
    ///
    /// # Errors
    ///
    /// As [`Self::evaluate`].
    pub fn evaluate_skip_cache(
        &self,
        board: &Board,
        hist: &BoardHistory,
        next_player: Player,
        sgf_meta: Option<&SgfMetadata>,
        params: &MiscNNInputParams,
        include_owner_map: bool,
    ) -> Result<NNOutput, EvalError> {
        self.evaluate_maybe_cached(
            board,
            hist,
            next_player,
            sgf_meta,
            params,
            include_owner_map,
            true,
        )
    }

    /// KataGo `NNEvaluator::evaluate`: the cache, around [`Self::compute`].
    #[expect(
        clippy::too_many_arguments,
        reason = "the arguments of KataGo's NNEvaluator::evaluate"
    )]
    fn evaluate_maybe_cached(
        &self,
        board: &Board,
        hist: &BoardHistory,
        next_player: Player,
        sgf_meta: Option<&SgfMetadata>,
        params: &MiscNNInputParams,
        include_owner_map: bool,
        skip_cache: bool,
    ) -> Result<NNOutput, EvalError> {
        let Some(cache) = &self.cache else {
            return self.compute(
                board,
                hist,
                next_player,
                sgf_meta,
                params,
                include_owner_map,
            );
        };
        let mut hash_params = *params;
        if self.model.num_input_meta_channels > 0 {
            hash_params.policy_optimism = 0.0;
        }
        let mut hash = nn_hash(board, hist, next_player, &hash_params);
        if let Some(meta) = self.required_meta(sgf_meta)? {
            hash ^= meta.hash(next_player);
        }
        let hit = if skip_cache { None } else { cache.get(hash) };
        if let Some(hit) = &hit
            && !(include_owner_map && hit.white_owner_map.is_none())
        {
            return Ok((**hit).clone());
        }
        let mut out = self.compute(
            board,
            hist,
            next_player,
            sgf_meta,
            params,
            include_owner_map,
        )?;
        if let Some(old) = hit {
            // A cached result without ownership: KataGo runs the net again only for the
            // ownership and keeps the cached values and policy.
            out = NNOutput {
                white_owner_map: out.white_owner_map.take(),
                ..(*old).clone()
            };
        }
        cache.set(hash, Arc::new(out.clone()));
        Ok(out)
    }

    /// The metadata the net reads: `None` for a net without metadata inputs, otherwise
    /// `sgf_meta`, which must be given and initialized. KataGo 1.18.1
    /// cpp/neuralnet/nneval.cpp checks the same in `NNEvaluator::evaluate` before the cache's
    /// hash and in `fillRowBufs` before the input row, with a fatal error.
    fn required_meta<'a>(
        &self,
        sgf_meta: Option<&'a SgfMetadata>,
    ) -> Result<Option<&'a SgfMetadata>, EvalError> {
        if self.model.num_input_meta_channels == 0 {
            return Ok(None);
        }
        match sgf_meta {
            None => Err(EvalError(format!(
                "SGFMetadata is required for {} but was not provided",
                self.model.name
            ))),
            Some(meta) if !meta.initialized => Err(EvalError(format!(
                "SGFMetadata is required for {} but was not initialized. Did you specify humanSLProfile=... in katago's config or via overrides?",
                self.model.name
            ))),
            Some(meta) => Ok(Some(meta)),
        }
    }

    /// Runs the net on a position. KataGo `NNEvaluator::evaluate` after the cache, and the
    /// backend.
    fn compute(
        &self,
        board: &Board,
        hist: &BoardHistory,
        next_player: Player,
        sgf_meta: Option<&SgfMetadata>,
        params: &MiscNNInputParams,
        include_owner_map: bool,
    ) -> Result<NNOutput, EvalError> {
        let (nx, ny) = (self.nn_x_len, self.nn_y_len);
        if board.x_size() > nx || board.y_size() > ny {
            return Err(EvalError(format!(
                "NNEvaluator was configured with nnXLen = {nx} nnYLen = {ny} but was asked to evaluate board with larger x or y size"
            )));
        }
        let mut params = *params;
        if self.model.num_input_meta_channels > 0 {
            params.policy_optimism = 0.0;
        }
        let meta_row = self.required_meta(sgf_meta)?.map(|meta| {
            let mut row = vec![0.0; self.model.num_input_meta_channels];
            meta.fill_row(&mut row, next_player, board.x_size() * board.y_size());
            row
        });
        let meta = meta_row.as_deref();
        let mut row_spatial = vec![0.0; nx * ny * NUM_FEATURES_SPATIAL_V7];
        let mut global = vec![0.0; NUM_FEATURES_GLOBAL_V7];
        fill_row_v7(
            board,
            hist,
            next_player,
            &params,
            nx,
            ny,
            true,
            &mut row_spatial,
            &mut global,
        );
        self.rows.fetch_add(1, Ordering::Relaxed);
        let (raw, symmetry) = self
            .run_net(&row_spatial, &global, meta, params.symmetry)
            .map_err(|e| EvalError(e.to_string()))?;
        let mut out = self.unpack(
            &raw,
            symmetry,
            params.policy_optimism as f32,
            include_owner_map,
        );
        self.postprocess_policy(board, hist, next_player, &params, &mut out)?;
        let values = self.raw_values(&raw.value, &raw.score_value);
        self.postprocess_values(board, hist, next_player, &values, &mut out)?;
        if let Some(owner) = &mut out.white_owner_map {
            for (pos, v) in owner.iter_mut().enumerate() {
                let (x, y) = (pos % nx, pos / nx);
                *v = if y >= board.y_size() || x >= board.x_size() {
                    0.0
                } else {
                    if !v.is_finite() {
                        return Err(EvalError("Got nonfinite for ownership".to_owned()));
                    }
                    let t = (*v * self.model.post_process_params.output_scale_multiplier).tanh();
                    if next_player == Player::White { t } else { -t }
                };
            }
        }
        out.policy_optimism_used = params.policy_optimism as f32;
        Ok(out)
    }

    /// Runs the net on one row, whose spatial features are without the symmetry, through the
    /// server threads, which choose a symmetry not given. Gives the outputs and the symmetry
    /// they were computed in.
    fn run_net(
        &self,
        row_spatial: &[f32],
        global: &[f32],
        meta: Option<&[f32]>,
        symmetry: i32,
    ) -> Result<(NetOutput, i32), BackendError> {
        let input = NetInput {
            batch: 1,
            x_len: self.nn_x_len,
            y_len: self.nn_y_len,
            spatial: row_spatial,
            global,
            meta,
        };
        match self.batcher.get_or_init(|| self.spawn_servers(1, 1)) {
            Ok(servers) => servers.evaluate(&input, symmetry),
            Err(e) => Err(e.clone()),
        }
    }

    /// The policy logits and ownership, symmetry undone, with policy optimism applied.
    /// KataGo `NeuralNet::getOutput` in `eigenbackend.cpp`.
    fn unpack(&self, raw: &NetOutput, symmetry: i32, optimism: f32, owner: bool) -> NNOutput {
        let (nx, ny) = (self.nn_x_len, self.nn_y_len);
        let area = nx * ny;
        let pc = self.model.num_policy_channels;
        let mut policy_probs = vec![0.0; area + 1];
        if pc == 2 || (pc == 4 && self.model.model_version >= 16) {
            let mixed: Vec<f32> = raw
                .policy
                .chunks_exact(pc)
                .map(|p| p[0] + (p[1] - p[0]) * optimism)
                .collect();
            copy_outputs_with_symmetry(&mixed, &mut policy_probs[..area], 1, ny, nx, symmetry);
            let pass = &raw.policy_pass;
            policy_probs[area] = pass[0] + (pass[1] - pass[0]) * optimism;
        } else {
            copy_outputs_with_symmetry(&raw.policy, &mut policy_probs[..area], 1, ny, nx, symmetry);
            policy_probs[area] = raw.policy_pass[0];
        }
        let white_owner_map = owner.then(|| {
            let mut map = vec![0.0; area];
            copy_outputs_with_symmetry(&raw.ownership, &mut map, 1, ny, nx, symmetry);
            map
        });
        NNOutput {
            nn_x_len: nx,
            nn_y_len: ny,
            policy_probs,
            white_win_prob: 0.0,
            white_loss_prob: 0.0,
            white_no_result_prob: 0.0,
            white_score_mean: 0.0,
            white_score_mean_sq: 0.0,
            white_lead: 0.0,
            var_time_left: 0.0,
            shortterm_winloss_error: 0.0,
            shortterm_score_error: 0.0,
            white_owner_map,
            policy_optimism_used: optimism,
            noised_policy_probs: None,
        }
    }

    /// The value channels by model version. KataGo `NeuralNet::getOutput` in `eigenbackend.cpp`.
    fn raw_values(&self, value: &[f32], score: &[f32]) -> RawValues {
        let (score_mean, score_stdev, lead, var_time_left, wl_error, score_error) =
            match self.model.model_version {
                9.. => (score[0], score[1], score[2], score[3], score[4], score[5]),
                8 => (score[0], score[1], score[2], score[3], 0.0, 0.0),
                _ => (score[0], score[1], score[0], 0.0, 0.0, 0.0),
            };
        RawValues {
            win: value[0],
            loss: value[1],
            no_result: value[2],
            score_mean,
            score_stdev,
            lead,
            var_time_left,
            shortterm_winloss_error: wl_error,
            shortterm_score_error: score_error,
        }
    }

    /// Softmax over the legal moves. KataGo `NNEvaluator::evaluate`.
    fn postprocess_policy(
        &self,
        board: &Board,
        hist: &BoardHistory,
        next_player: Player,
        params: &MiscNNInputParams,
        out: &mut NNOutput,
    ) -> Result<(), EvalError> {
        let (nx, ny) = (self.nn_x_len, self.nn_y_len);
        let policy = &mut out.policy_probs;
        let scaling =
            self.model.post_process_params.output_scale_multiplier / params.nn_policy_temperature;
        let is_legal: Vec<bool> = (0..policy.len())
            .map(|i| {
                hist.is_legal(
                    board,
                    pos_to_loc(i, board.x_size(), board.y_size(), nx, ny),
                    next_player,
                )
            })
            .collect();
        let mut max_policy = -1e25f32;
        for (p, &legal) in policy.iter_mut().zip(&is_legal) {
            *p = if legal { *p * scaling } else { -1e30 };
            // Each move is checked, as the cap on the pass below would hide a pass logit that
            // is not finite from the check of the sum.
            if !p.is_finite() {
                return Err(EvalError("Got nonfinite for policy".to_owned()));
            }
            max_policy = max_policy.max(*p);
        }
        let legal_count = is_legal.iter().filter(|&&l| l).count();
        let mut policy_sum = 0.0f32;
        if params.enable_passing_hacks {
            // Caps the pass prior at 95%, 19 times the other moves.
            let last = policy.len() - 1;
            for p in &mut policy[..last] {
                *p = (*p - max_policy).exp();
                policy_sum += *p;
            }
            policy[last] = ((policy[last] - max_policy).exp())
                .min(policy_sum * 19.0)
                .max(1e-20);
            policy_sum += policy[last];
        } else {
            for p in policy.iter_mut() {
                *p = (*p - max_policy).exp();
                policy_sum += *p;
            }
        }
        if !policy_sum.is_finite() {
            return Err(EvalError("Got nonfinite for policy sum".to_owned()));
        }
        for (p, &legal) in policy.iter_mut().zip(&is_legal) {
            *p = if !legal {
                -1.0
            } else if policy_sum <= 0.0 {
                // All legal moves rounded to 0.
                1.0 / legal_count as f32
            } else {
                *p / policy_sum
            };
        }
        Ok(())
    }

    /// Win, loss, score and error values from the logits. KataGo `NNEvaluator::evaluate`, for
    /// model versions 4 and later.
    fn postprocess_values(
        &self,
        _board: &Board,
        hist: &BoardHistory,
        next_player: Player,
        raw: &RawValues,
        out: &mut NNOutput,
    ) -> Result<(), EvalError> {
        let p = &self.model.post_process_params;
        let scale = f64::from(p.output_scale_multiplier);
        let win_logits = f64::from(raw.win) * scale;
        let loss_logits = f64::from(raw.loss) * scale;
        let mut no_result_logits = f64::from(raw.no_result) * scale;
        let no_result_impossible = hist.rules.ko_rule != KoRule::Simple
            && hist.rules.scoring_rule != ScoringRule::Territory;
        if no_result_impossible {
            no_result_logits -= 100_000.0;
        }
        let max_logits = win_logits.max(loss_logits).max(no_result_logits);
        let mut win = (win_logits - max_logits).exp();
        let mut loss = (loss_logits - max_logits).exp();
        let mut no_result = (no_result_logits - max_logits).exp();
        if no_result_impossible {
            no_result = 0.0;
        }
        let prob_sum = win + loss + no_result;
        win /= prob_sum;
        loss /= prob_sum;
        no_result /= prob_sum;

        let mut score_mean = f64::from(raw.score_mean) * scale * p.score_mean_multiplier;
        let score_stdev = soft_plus(f64::from(raw.score_stdev) * scale) * p.score_stdev_multiplier;
        let mut score_mean_sq = score_mean * score_mean + score_stdev * score_stdev;
        let mut lead = f64::from(raw.lead) * scale * p.lead_multiplier;
        let var_time_left =
            soft_plus(f64::from(raw.var_time_left) * scale) * p.variance_time_multiplier;
        // Make the score conditional on a result unconditional; no result counts as 0.
        score_mean *= 1.0 - no_result;
        score_mean_sq *= 1.0 - no_result;
        lead *= 1.0 - no_result;

        let wl_pre = f64::from(raw.shortterm_winloss_error) * scale;
        let score_pre = f64::from(raw.shortterm_score_error) * scale;
        let (wl_error, score_error) = match self.model.model_version {
            14.. => {
                let s = soft_plus(wl_pre * 0.5);
                let t = soft_plus(score_pre * 0.5);
                (
                    (s * s * p.shortterm_value_error_multiplier).sqrt(),
                    (t * t * p.shortterm_score_error_multiplier).sqrt(),
                )
            }
            10..=13 => (
                (soft_plus(wl_pre) * p.shortterm_value_error_multiplier).sqrt(),
                (soft_plus(score_pre) * p.shortterm_score_error_multiplier).sqrt(),
            ),
            _ => (soft_plus(wl_pre), soft_plus(score_pre) * 10.0),
        };
        let all_finite = [
            prob_sum,
            score_mean,
            score_mean_sq,
            lead,
            var_time_left,
            wl_error,
            score_error,
        ]
        .iter()
        .all(|x| x.is_finite());
        if !all_finite {
            return Err(EvalError("Got nonfinite for nneval value".to_owned()));
        }

        let white = next_player == Player::White;
        out.white_win_prob = (if white { win } else { loss }) as f32;
        out.white_loss_prob = (if white { loss } else { win }) as f32;
        out.white_no_result_prob = no_result as f32;
        out.white_score_mean = if white {
            score_mean as f32
        } else {
            -(score_mean as f32)
        };
        out.white_score_mean_sq = score_mean_sq as f32;
        out.white_lead = if white { lead as f32 } else { -(lead as f32) };
        if self.model.model_version >= 9 {
            out.var_time_left = var_time_left as f32;
            out.shortterm_winloss_error = wl_error as f32;
            out.shortterm_score_error = score_error as f32;
        } else {
            out.var_time_left = -1.0;
            out.shortterm_winloss_error = -1.0;
            out.shortterm_score_error = -1.0;
        }
        Ok(())
    }
}

#[cfg(test)]
mod tests {
    use super::super::backend::{ComputeHandle, HandleParams, SharedHandle};
    use super::*;

    fn b10c128() -> ModelDesc {
        let root = Path::new(env!("CARGO_MANIFEST_DIR")).join("../..");
        ModelDesc::load(&root.join("reference/model/kata1-b10c128-s1141046784-d204142634.txt.gz"))
            .unwrap()
    }

    fn cpu(desc: &ModelDesc) -> NNEvaluator {
        NNEvaluator::new(desc, 9, 9, BackendKind::Cpu, WeightPrecision::F32).unwrap()
    }

    /// The evaluation of the empty 9x9 board, its symmetry left to the evaluator.
    fn evaluate(eval: &NNEvaluator) -> Result<NNOutput, EvalError> {
        let board = Board::new(9, 9).unwrap();
        let rules = Rules::parse("japanese").unwrap();
        let hist = BoardHistory::new(
            &board,
            Player::Black,
            rules,
            0,
            BoardHistoryModes::default(),
        );
        let params = MiscNNInputParams::default();
        eval.evaluate(&board, &hist, Player::Black, None, &params, true)
    }

    #[test]
    fn the_first_evaluation_starts_the_server_not_started() {
        let desc = b10c128();
        let mut started = cpu(&desc);
        started.set_randomize(Some("seed"));
        started.start_servers(1, 1).unwrap();
        let mut unstarted = cpu(&desc);
        unstarted.set_randomize(Some("seed"));
        assert_eq!(unstarted.max_batch_size(), None);
        for _ in 0..4 {
            assert_eq!(
                evaluate(&unstarted).unwrap(),
                evaluate(&started).unwrap(),
                "the same symmetries drawn"
            );
        }
        assert_eq!(unstarted.max_batch_size(), Some(1));
        assert_eq!(unstarted.stats(), (4, 4));
    }

    /// A model whose context scales the outputs, and whose handles cannot be made.
    struct Scaling(ModelDesc);

    struct ScalingContext(ModelHeader);

    impl LoadedModel for Scaling {
        fn desc(&self) -> &ModelDesc {
            &self.0
        }
        fn create_context(&self, _: &ContextParams) -> Result<Arc<dyn ComputeContext>, ModelError> {
            let mut header = ModelHeader::from(&self.0);
            header.post_process_params.output_scale_multiplier = 8.0;
            Ok(Arc::new(ScalingContext(header)))
        }
    }

    impl ComputeContext for ScalingContext {
        fn name(&self) -> &'static str {
            "scaling"
        }
        fn batch_policy(&self) -> BatchPolicy {
            BatchPolicy::Dynamic
        }
        fn model_header(&self) -> &ModelHeader {
            &self.0
        }
        fn create_handle(
            self: Arc<Self>,
            _: &HandleParams,
        ) -> Result<Box<dyn ComputeHandle>, BackendError> {
            Err(BackendError("no room".to_owned()))
        }
    }

    /// A net that gives the same outputs for every position of a batch of 1.
    struct Constant(ModelDesc, NetOutput);

    struct ConstantContext(ModelHeader, NetOutput);

    impl LoadedModel for Constant {
        fn desc(&self) -> &ModelDesc {
            &self.0
        }
        fn create_context(&self, _: &ContextParams) -> Result<Arc<dyn ComputeContext>, ModelError> {
            let header = ModelHeader::from(&self.0);
            Ok(Arc::new(ConstantContext(header, self.1.clone())))
        }
    }

    impl ComputeContext for ConstantContext {
        fn name(&self) -> &'static str {
            "constant"
        }
        fn batch_policy(&self) -> BatchPolicy {
            BatchPolicy::Dynamic
        }
        fn model_header(&self) -> &ModelHeader {
            &self.0
        }
        fn create_handle(
            self: Arc<Self>,
            _: &HandleParams,
        ) -> Result<Box<dyn ComputeHandle>, BackendError> {
            let run = |c: &Self, _: &NetInput<'_>| Ok(c.1.clone());
            Ok(Box::new(SharedHandle::new(self, run, false)))
        }
    }

    #[test]
    fn outputs_that_are_not_finite_are_errors() {
        let desc = b10c128();
        let area = 81;
        let channels = ModelHeader::from(&desc).num_policy_channels;
        let zeros = NetOutput {
            policy: vec![0.0; area * channels],
            policy_pass: vec![0.0; channels],
            value: vec![0.0; 3],
            score_value: vec![0.0; 6],
            ownership: vec![0.0; area],
        };
        let evaluate_net = |change: fn(&mut NetOutput)| {
            let mut out = zeros.clone();
            change(&mut out);
            let model = Constant(desc.clone(), out);
            evaluate(&NNEvaluator::with_model(&model, 9, 9).unwrap()).map(drop)
        };
        let error = |what: &str| Err(EvalError(format!("Got nonfinite for {what}")));
        assert_eq!(evaluate_net(|_| {}), Ok(()));
        // The cap on the pass would hide this one from the sum of the policy.
        let pass = evaluate_net(|o| o.policy_pass.fill(f32::NEG_INFINITY));
        assert_eq!(pass, error("policy"));
        let owner = evaluate_net(|o| o.ownership[40] = f32::NAN);
        assert_eq!(owner, error("ownership"));
    }

    #[test]
    fn outputs_are_read_as_the_context_scales_them() {
        let eval = NNEvaluator::with_model(&Scaling(b10c128()), 9, 9).unwrap();
        let scale = eval.model.post_process_params.output_scale_multiplier;
        assert!((scale - 8.0).abs() < f32::EPSILON);
    }

    #[test]
    fn a_server_that_cannot_start_is_an_error_at_the_start_and_at_an_evaluation() {
        let mut eval = NNEvaluator::with_model(&Scaling(b10c128()), 9, 9).unwrap();
        assert_eq!(evaluate(&eval), Err(EvalError("no room".to_owned())));
        assert_eq!(
            eval.start_servers(2, 8),
            Err(BackendError("no room".to_owned()))
        );
    }
}
