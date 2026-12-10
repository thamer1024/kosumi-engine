//! The interface between the evaluator and the code that runs the net, so that the CPU and
//! the GPU backends can replace each other. KataGo 1.18.1 `cpp/neuralnet/nninterface.h`.

use std::fmt;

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

/// Runs a loaded model on batches of positions. KataGo's `ComputeHandle` and `getOutput`.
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

    /// The backend built in whose [`Self::label`] is `name`, ignoring case.
    #[must_use]
    pub fn from_label(name: &str) -> Option<Self> {
        let mut all = Self::auto_order();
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
}

pub trait Backend: Send + Sync {
    /// The backend's name, for logs.
    fn name(&self) -> &'static str;

    /// The device it runs on, such as a GPU's name, as KataGo logs it at startup.
    fn device(&self) -> String {
        self.name().to_owned()
    }

    /// How it wants its evaluations batched.
    fn batch_policy(&self) -> BatchPolicy;

    /// Readies the backend for batches of up to `max_batch_size`, as KataGo makes each
    /// `ComputeHandle` for its server thread's batch size. TensorRT builds its engine here.
    ///
    /// # Errors
    ///
    /// The backend could not be readied.
    fn prepare(&self, max_batch_size: usize) -> Result<(), BackendError> {
        let _ = max_batch_size;
        Ok(())
    }

    /// Runs the net on one batch.
    ///
    /// # Errors
    ///
    /// The device failed.
    fn apply(&self, input: &NetInput<'_>) -> Result<NetOutput, BackendError>;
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
