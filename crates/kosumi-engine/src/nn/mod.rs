//! The neural net: inputs, model loading and evaluation. KataGo 1.18.1 `cpp/neuralnet/`.

pub mod backend;
pub(crate) mod batcher;
pub(crate) mod cache;
pub(crate) mod compute;
#[cfg(feature = "cuda")]
pub(crate) mod cuda;
pub(crate) mod desc;
pub mod eval;
#[cfg(feature = "wgpu")]
pub(crate) mod gpu;
pub mod inputs;
#[cfg(feature = "metal")]
pub(crate) mod metal;
#[cfg(any(feature = "cuda", feature = "tensorrt"))]
pub mod nvidia;
pub mod onnx;
#[cfg(feature = "opencl")]
pub(crate) mod opencl;
pub(crate) mod profile;
pub mod sgfmetadata;
pub mod symmetry;
#[cfg(feature = "tensorrt")]
pub mod trt;
