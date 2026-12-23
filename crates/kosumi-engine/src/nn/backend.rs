//! The interface between the evaluator and the code that runs the net, so that the CPU and
//! the GPU backends can replace each other. KataGo 1.18.1 `cpp/neuralnet/nninterface.h`.
//!
//! As in KataGo, a [`LoadedModel`] makes one [`ComputeContext`] for the evaluator, and each
//! server thread makes its own [`ComputeHandle`] from it and runs its batches on that.

use std::fmt;
use std::sync::Arc;

use super::desc::{ModelDesc, ModelError, ModelPostProcessParams};

/// The inputs of one batch, NHWC.
#[derive(Debug, Clone, Copy)]
pub struct NetInput<'a> {
    /// Number of positions in the batch.
    pub batch: usize,
    /// Width the net runs at.
    pub x_len: usize,
    /// Height the net runs at.
    pub y_len: usize,
    /// `batch × y_len × x_len × spatial channels`. Channel 0 is 1 on the board and 0 off it.
    pub spatial: &'a [f32],
    /// `batch × global channels`.
    pub global: &'a [f32],
    /// `batch × metadata channels`, for a model with an SGF metadata encoder.
    pub meta: Option<&'a [f32]>,
}

/// The raw outputs of one batch, before KataGo's postprocessing, from the view of the player to
/// move.
#[derive(Debug, Clone, PartialEq)]
pub struct NetOutput {
    /// `batch × y_len × x_len × policy channels` logits.
    pub policy: Vec<f32>,
    /// `batch × policy channels` pass logits.
    pub policy_pass: Vec<f32>,
    /// `batch × 3`: win, loss and no-result logits.
    pub value: Vec<f32>,
    /// `batch × score value channels`.
    pub score_value: Vec<f32>,
    /// `batch × y_len × x_len` ownership before `tanh`.
    pub ownership: Vec<f32>,
}

/// How a backend wants its evaluations batched. KataGo `NeuralNet::BatchPolicy`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub enum BatchPolicy {
    /// Any batch size; larger batches amortize each call, so server threads gather the
    /// evaluations that are waiting. The GPU backends.
    Dynamic,
    /// One batch size, short batches padded up to it.
    FixedShape,
    /// Each evaluation runs on the thread that asks for it; batching buys nothing. The CPU.
    CpuLocal,
}

/// A failure of a backend while running the net, such as a lost GPU device.
#[derive(Debug, Clone, PartialEq, Eq)]
pub struct BackendError(pub String);

/// A device library's error as a [`BackendError`].
#[cfg(any(feature = "wgpu", feature = "cuda"))]
pub(crate) fn err(e: impl fmt::Display) -> BackendError {
    BackendError(e.to_string())
}

impl fmt::Display for BackendError {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        f.write_str(&self.0)
    }
}

impl std::error::Error for BackendError {}

impl From<BackendError> for super::desc::ModelError {
    fn from(e: BackendError) -> Self {
        Self(e.0)
    }
}

/// Where the net runs. KataGo picks its backend when it is built (`USE_BACKEND` in
/// `cpp/CMakeLists.txt`); here a cargo feature builds a backend in and this picks among those
/// built in.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
#[non_exhaustive]
pub enum BackendKind {
    /// The CPU, as KataGo's Eigen backend.
    #[default]
    Cpu,
    /// The first of the backends built in that starts, in [`Self::auto_order`]: NVIDIA's
    /// where their runtime libraries are installed, otherwise the GPU through Metal or wgpu,
    /// otherwise the CPU. Not in KataGo, whose build picks one (DIFFERENCES.md).
    Auto,
    /// A GPU through wgpu (Vulkan, DirectX 12 or Metal), in the part of KataGo's OpenCL
    /// backend. Needs the `wgpu` feature.
    #[cfg(feature = "wgpu")]
    Wgpu,
    /// An NVIDIA GPU through CUDA, as KataGo's CUDA backend. Needs the `cuda` feature.
    #[cfg(feature = "cuda")]
    Cuda,
    /// An NVIDIA GPU through TensorRT, as KataGo's TensorRT backend. Needs the `tensorrt`
    /// feature.
    #[cfg(feature = "tensorrt")]
    TensorRt,
    /// A GPU through OpenCL, as KataGo's OpenCL backend. Needs the `opencl` feature.
    #[cfg(feature = "opencl")]
    OpenCl,
    /// An Apple GPU through Metal: Metal Fused or KataGo's MPSGraph backend, falling back to wgpu (on Metal)
    /// where it cannot run. Needs the `metal` feature.
    #[cfg(feature = "metal")]
    Metal,
}

impl BackendKind {
    /// A name for people: `"TensorRT"`, `"CUDA"`, `"Metal"`, `"OpenCL"`, `"wgpu"`, `"CPU"` or `"auto"`.
    #[must_use]
    pub fn label(self) -> &'static str {
        match self {
            Self::Cpu => "CPU",
            Self::Auto => "auto",
            #[cfg(feature = "wgpu")]
            Self::Wgpu => "wgpu",
            #[cfg(feature = "cuda")]
            Self::Cuda => "CUDA",
            #[cfg(feature = "tensorrt")]
            Self::TensorRt => "TensorRT",
            #[cfg(feature = "metal")]
            Self::Metal => "Metal",
            #[cfg(feature = "opencl")]
            Self::OpenCl => "OpenCL",
        }
    }

    /// The backend built in whose [`Self::label`] is `name`, ignoring case. wgpu is found
    /// whenever it is built in, also where [`Self::auto_order`] leaves it out for Metal (on
    /// Apple's systems), so that it can be asked for by name, as the iPad app's wgpu button
    /// does.
    #[must_use]
    pub fn from_label(name: &str) -> Option<Self> {
        let mut all = Self::auto_order();
        #[cfg(feature = "wgpu")]
        if !all.contains(&Self::Wgpu) {
            all.push(Self::Wgpu);
        }
        all.push(Self::Auto);
        all.into_iter()
            .find(|k| k.label().eq_ignore_ascii_case(name))
    }

    /// The backends [`Self::Auto`] tries, in turn: CUDA, TensorRT, Metal (on Apple's systems),
    /// OpenCL, wgpu, then the CPU, of those built in. CUDA comes before TensorRT because, with
    /// its CUDA graphs, it is about twice as fast with 4 search threads
    /// (b10c128 on an RTX 4070 Ti, DIFFERENCES.md); where its libraries (cuBLAS,
    /// NVRTC) are missing it fails to start and TensorRT is tried next.
    #[must_use]
    #[expect(
        clippy::vec_init_then_push,
        reason = "each push but the last is built in by its own feature"
    )]
    pub fn auto_order() -> Vec<Self> {
        let mut order = Vec::new();
        #[cfg(feature = "cuda")]
        order.push(Self::Cuda);
        #[cfg(feature = "tensorrt")]
        order.push(Self::TensorRt);
        #[cfg(all(feature = "metal", target_vendor = "apple"))]
        order.push(Self::Metal);
        #[cfg(feature = "opencl")]
        order.push(Self::OpenCl);
        #[cfg(all(feature = "wgpu", not(all(feature = "metal", target_vendor = "apple"))))]
        order.push(Self::Wgpu);
        order.push(Self::Cpu);
        order
    }

    /// Refuses a backend that [`Self::Auto`] should pass over because its device is only the CPU:
    /// OpenCL drivers for the CPU and software GPUs are many times slower than [`Self::Cpu`].
    /// Naming the backend, or its device in `opencl_device` (-1 for any), still runs it
    /// (DIFFERENCES.md).
    pub(crate) fn check_auto_device(self, opencl_device: i32) -> Result<(), BackendError> {
        let _ = opencl_device;
        match self {
            #[cfg(feature = "opencl")]
            Self::OpenCl if opencl_device < 0 => super::opencl::check_not_only_cpus(),
            #[cfg(feature = "opencl")]
            Self::OpenCl => Ok(()),
            #[cfg(feature = "wgpu")]
            Self::Wgpu => super::gpu::wgpu_dev::check_not_a_cpu(),
            #[cfg(feature = "cuda")]
            Self::Cuda => Ok(()),
            #[cfg(feature = "tensorrt")]
            Self::TensorRt => Ok(()),
            #[cfg(feature = "metal")]
            Self::Metal => Ok(()),
            Self::Cpu | Self::Auto => Ok(()),
        }
    }
}

/// Takes the lines a backend logs, as KataGo's `Logger` does. It may be called from any thread.
pub type LogSink = Arc<dyn Fn(&str) + Send + Sync>;

/// What the evaluator reads of a model to prepare inputs and decode outputs: KataGo's
/// `ModelDesc` without its weights, which a context need not keep once the device has them.
#[derive(Debug, Clone, PartialEq)]
pub struct ModelHeader {
    /// The model's internal name.
    pub name: String,
    /// The model's version, which says how its outputs are read.
    pub model_version: i32,
    /// Channels of the metadata input, 0 for a model without one.
    pub num_input_meta_channels: usize,
    /// Channels of the policy output.
    pub num_policy_channels: usize,
    /// The multipliers of the outputs.
    pub post_process_params: ModelPostProcessParams,
    /// KataGo `ModelDesc::preferPassAliveUnderSuicideRules`.
    pub prefer_pass_alive_under_suicide_rules: bool,
    /// KataGo `ModelDesc::preferExcludeTerritoryAdjacentToAtari`.
    pub prefer_exclude_territory_adjacent_to_atari: bool,
}

impl From<&ModelDesc> for ModelHeader {
    fn from(desc: &ModelDesc) -> Self {
        let count = |channels: i32| usize::try_from(channels).unwrap_or(0);
        Self {
            name: desc.name.clone(),
            model_version: desc.model_version,
            num_input_meta_channels: count(desc.num_input_meta_channels),
            num_policy_channels: count(desc.num_policy_channels),
            post_process_params: desc.post_process_params,
            prefer_pass_alive_under_suicide_rules: desc.prefer_pass_alive_under_suicide_rules,
            prefer_exclude_territory_adjacent_to_atari: desc
                .prefer_exclude_territory_adjacent_to_atari,
        }
    }
}

/// What every backend needs to make a context. The arguments of KataGo `createComputeContext`
/// that do not belong to one backend; those that do are in that backend's settings.
#[derive(Clone)]
pub struct ContextParams {
    /// Width the net runs at.
    pub nn_x_len: usize,
    /// Height the net runs at.
    pub nn_y_len: usize,
    /// Where the backend logs.
    pub log: LogSink,
}

#[cfg(test)]
impl ModelHeader {
    /// A header for tests whose nets are made up.
    pub(crate) fn made_up() -> Self {
        Self {
            name: "made-up".to_owned(),
            model_version: 8,
            num_input_meta_channels: 0,
            num_policy_channels: 2,
            post_process_params: ModelPostProcessParams::default(),
            prefer_pass_alive_under_suicide_rules: false,
            prefer_exclude_territory_adjacent_to_atari: false,
        }
    }
}

#[cfg(test)]
impl ContextParams {
    /// Square nets of `nn_len`, logging nowhere.
    pub(crate) fn unlogged(nn_len: usize) -> Self {
        Self {
            nn_x_len: nn_len,
            nn_y_len: nn_len,
            log: Arc::new(|_| {}),
        }
    }
}

/// What a server thread needs to make its handle. The arguments of KataGo
/// `createComputeHandle` that the backends here read.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct HandleParams {
    /// The most positions one batch will hold.
    pub max_batch_size: usize,
    /// Which server thread the handle is for, from 0: a backend may run each thread on a
    /// device of its own, as KataGo's Metal backend does (`metalDeviceToUseThread<N>`).
    /// KataGo `createComputeHandle`'s `serverThreadIdx`.
    pub server_thread_idx: usize,
}

/// The runs of one startup warmup, each pass one batch of every size from 1 to its limit. KataGo
/// 1.19.0 `NeuralNet::WarmupConfig::Passes`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct WarmupPasses {
    /// The limit of the first pass, run in warmup mode ([`ComputeHandle::set_is_warmup`]). At
    /// least a batch of 1 always runs.
    pub warmup_mode_max_batch_size: usize,
    /// The limit of the second pass, run as usual; 0 for none.
    pub ordinary_max_batch_size: usize,
}

impl Default for WarmupPasses {
    fn default() -> Self {
        Self {
            warmup_mode_max_batch_size: 1,
            ordinary_max_batch_size: 0,
        }
    }
}

/// The startup warmup a handle needs before it serves evaluations. The limits may be over the
/// handle's max batch size, which caps them. KataGo 1.19.0 `NeuralNet::WarmupConfig`.
#[derive(Debug, Clone, Copy, Default, PartialEq, Eq)]
pub struct WarmupConfig {
    /// Before searches.
    pub normal: WarmupPasses,
    /// Before measuring speed, when no batch size should meet its one-time work later.
    pub for_timing: WarmupPasses,
}

/// A model read from its file, with the settings of the backend to run it on. KataGo
/// `LoadedModel`.
pub trait LoadedModel: Send + Sync {
    /// The model as read. KataGo `getModelDesc`.
    fn desc(&self) -> &ModelDesc;

    /// Opens the device for this model. KataGo `createComputeContext`.
    ///
    /// # Errors
    ///
    /// The device or its libraries could not be started, or the model has layers the backend
    /// does not run.
    fn create_context(&self, params: &ContextParams)
    -> Result<Arc<dyn ComputeContext>, ModelError>;
}

/// An opened device and what the handles on it share. KataGo `ComputeContext`.
pub trait ComputeContext: Send + Sync {
    /// The backend's name, for logs.
    fn name(&self) -> &'static str;

    /// The device it runs on, such as a GPU's name, as KataGo logs it at startup.
    fn device(&self) -> String {
        self.name().to_owned()
    }

    /// How it wants its evaluations batched. KataGo `getBatchPolicy`.
    fn batch_policy(&self) -> BatchPolicy;

    /// The server threads to run when the config does not set `numNNServerThreadsPerModel`:
    /// 1, as KataGo. Not KataGo's: a backend may want more (DIFFERENCES.md).
    fn default_server_threads(&self) -> usize {
        1
    }

    /// The model as the backend runs it: making the context may have changed how its outputs
    /// are scaled (KataGo `applyScale8ToReduceActivations`), so the outputs are decoded by
    /// this and not by [`LoadedModel::desc`].
    fn model_header(&self) -> &ModelHeader;

    /// Makes the handle of one server thread, on that thread. The handle keeps the context
    /// alive. KataGo `createComputeHandle`, with `createInputBuffers`.
    ///
    /// # Errors
    ///
    /// The device has no room for the net and its buffers, or could not build it.
    fn create_handle(
        self: Arc<Self>,
        params: &HandleParams,
    ) -> Result<Box<dyn ComputeHandle>, BackendError>;
}

/// One server thread's own net, buffers and queue. It stays on the thread that made it. KataGo
/// `ComputeHandle` and `InputBuffers`.
pub trait ComputeHandle {
    /// Whether the net computes in fp16 here. KataGo `isUsingFP16`.
    fn is_using_fp16(&self) -> bool;

    /// The warmup the handle needs. KataGo 1.19.0 `getWarmupConfig`, by default one batch of 1.
    fn warmup_config(&self) -> WarmupConfig {
        WarmupConfig::default()
    }

    /// Says whether the runs from now on are a warmup, which a backend may treat leniently, and
    /// gives what it was before. KataGo `setIsWarmup`; by default it makes no difference.
    fn set_is_warmup(&mut self, _is_warmup: bool) -> bool {
        false
    }

    /// Runs the net on one batch, of 1 to [`HandleParams::max_batch_size`] positions whose
    /// spatial features already have their symmetry. KataGo `getOutput`.
    ///
    /// # Errors
    ///
    /// The device failed. The handle is not used again.
    fn get_output(&mut self, input: &NetInput<'_>) -> Result<NetOutput, BackendError>;
}

/// The handle of a context that runs the net for any thread itself and keeps nothing for each
/// one.
pub(crate) struct SharedHandle<C> {
    context: Arc<C>,
    run: fn(&C, &NetInput<'_>) -> Result<NetOutput, BackendError>,
    using_fp16: bool,
}

impl<C> SharedHandle<C> {
    /// A handle that gives its batches to `run` on `context`.
    pub(crate) fn new(
        context: Arc<C>,
        run: fn(&C, &NetInput<'_>) -> Result<NetOutput, BackendError>,
        using_fp16: bool,
    ) -> Self {
        Self {
            context,
            run,
            using_fp16,
        }
    }
}

impl<C> ComputeHandle for SharedHandle<C> {
    fn is_using_fp16(&self) -> bool {
        self.using_fp16
    }

    fn get_output(&mut self, input: &NetInput<'_>) -> Result<NetOutput, BackendError> {
        (self.run)(&self.context, input)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn backends_are_found_by_their_labels() {
        assert_eq!(BackendKind::from_label("cpu"), Some(BackendKind::Cpu));
        assert_eq!(BackendKind::from_label("Auto"), Some(BackendKind::Auto));
        assert_eq!(BackendKind::from_label("no-such-backend"), None);
        for kind in BackendKind::auto_order() {
            assert_eq!(BackendKind::from_label(kind.label()), Some(kind));
        }
        #[cfg(feature = "wgpu")]
        assert_eq!(BackendKind::from_label("wgpu"), Some(BackendKind::Wgpu));
    }

    #[test]
    fn the_cpu_and_a_device_asked_for_by_number_pass_the_check_of_auto() {
        assert!(BackendKind::Cpu.check_auto_device(-1).is_ok());
        #[cfg(feature = "opencl")]
        assert!(BackendKind::OpenCl.check_auto_device(0).is_ok());
    }

    #[test]
    fn auto_tries_nvidia_first_and_the_cpu_last() {
        let order = BackendKind::auto_order();
        assert_eq!(order.last(), Some(&BackendKind::Cpu));
        assert!(!order.contains(&BackendKind::Auto));
        #[cfg(feature = "cuda")]
        assert_eq!(order[0], BackendKind::Cuda);
        #[cfg(all(feature = "tensorrt", not(feature = "cuda")))]
        assert_eq!(order[0], BackendKind::TensorRt);
        #[cfg(all(feature = "cuda", feature = "tensorrt"))]
        assert_eq!(order[1], BackendKind::TensorRt);
    }
}
