//! The neural net: inputs, model loading and evaluation. KataGo 1.19.0 `cpp/neuralnet/`.

mod aligned;
pub mod backend;
pub(crate) mod batcher;
pub(crate) mod cache;
pub(crate) mod compute;
mod cpu_kernels;
mod cpu_simd;
#[cfg(feature = "cuda")]
pub(crate) mod cuda;
pub(crate) mod desc;
pub mod eval;
#[cfg(test)]
pub(crate) mod faulty_net_tests;
#[cfg(feature = "wgpu")]
pub(crate) mod gpu;
pub mod inputs;
#[cfg(feature = "metal")]
pub(crate) mod metal;
pub mod net_header;
#[cfg(any(feature = "cuda", feature = "tensorrt"))]
pub mod nvidia;
pub mod onnx;
#[cfg(feature = "opencl")]
pub(crate) mod opencl;
mod packed;
pub(crate) mod profile;
pub mod sgfmetadata;
pub mod symmetry;
#[cfg(any(
    feature = "cuda",
    feature = "opencl",
    feature = "tensorrt",
    all(feature = "metal", any(target_vendor = "apple", test))
))]
pub(crate) mod tensor_limits;
#[cfg(feature = "tensorrt")]
pub mod trt;
