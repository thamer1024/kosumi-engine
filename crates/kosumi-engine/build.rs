//! Builds the C++ shim of the TensorRT backend (`src/nn/trt/shim.cpp`) with the `tensorrt`
//! feature. Where TensorRT and the CUDA runtime are not on the compiler's own paths, these
//! name them:
//!
//! - `TENSORRT_INCLUDE_DIR`: TensorRT's headers.
//! - `CUDA_INCLUDE_DIR`, `CUDA_LIB_DIR`: the CUDA runtime's (`cuda_runtime_api.h`,
//!   `cudart_static`); by default `$CUDA_PATH/include` and `$CUDA_PATH/lib64` (`lib/x64` on
//!   Windows) when `CUDA_PATH` is set.
//!
//! TensorRT's libraries are not linked: the program loads them when it starts
//! (`src/nn/nvidia.rs`), so that it runs, on another backend, where they are not installed. The
//! CUDA runtime is linked statically; it opens the driver when first called.

fn main() {
    println!("cargo::rerun-if-changed=build.rs");
    for var in [
        "TENSORRT_INCLUDE_DIR",
        "CUDA_INCLUDE_DIR",
        "CUDA_LIB_DIR",
        "CUDA_PATH",
    ] {
        println!("cargo::rerun-if-env-changed={var}");
    }
    windows_stack();
    git_rev();
    #[cfg(feature = "tensorrt")]
    build_tensorrt_shim();
}

/// The git revision the engine is built from, for `StartInfo::git_rev`: `git describe
/// --always --dirty` (a commit hash, `-dirty` when files differ from it), or `unknown` outside
/// a git checkout. Built again when the commit, the index or the sources change, so that
/// `-dirty` stays true.
fn git_rev() {
    use std::process::Command;
    let git = |args: &[&str]| {
        Command::new("git")
            .args(args)
            .output()
            .ok()
            .filter(|o| o.status.success())
            .and_then(|o| String::from_utf8(o.stdout).ok())
            .map(|s| s.trim().to_owned())
            .filter(|s| !s.is_empty())
    };
    let rev = git(&["describe", "--always", "--dirty", "--abbrev=12"])
        .unwrap_or_else(|| "unknown".to_owned());
    println!("cargo::rustc-env=KOSUMI_GIT_REV={rev}");
    if let Some(dir) = git(&["rev-parse", "--absolute-git-dir"]) {
        for file in ["HEAD", "index"] {
            println!("cargo::rerun-if-changed={dir}/{file}");
        }
        if let Some(head_ref) = git(&["symbolic-ref", "-q", "HEAD"]) {
            println!("cargo::rerun-if-changed={dir}/{head_ref}");
        }
    }
    println!("cargo::rerun-if-changed=src");
}

/// An 8 MB main thread stack on Windows, as KataGo 1.18.1 links (`cpp/CMakeLists.txt`,
/// `/STACK:8388608`); Windows' default is 1 MB. cuDNN 9's choice of convolution algorithm
/// (`cudnnGetConvolutionForwardAlgorithm_v7`) overflowed 1 MB there.
fn windows_stack() {
    const STACK_BYTES: u32 = 8_388_608;
    if std::env::var("CARGO_CFG_TARGET_OS").is_ok_and(|os| os == "windows") {
        if std::env::var("CARGO_CFG_TARGET_ENV").is_ok_and(|env| env == "msvc") {
            println!("cargo::rustc-link-arg=/STACK:{STACK_BYTES}");
        } else {
            println!("cargo::rustc-link-arg=-Wl,--stack,{STACK_BYTES}");
        }
    }
}

#[cfg(feature = "tensorrt")]
fn build_tensorrt_shim() {
    use std::env;
    use std::path::PathBuf;

    println!("cargo::rerun-if-changed=src/nn/trt/shim.cpp");
    let windows = env::var("CARGO_CFG_TARGET_OS").is_ok_and(|os| os == "windows");
    let cuda_path = env::var_os("CUDA_PATH").map(PathBuf::from);
    let dir = |var: &str, under_cuda: &str| {
        env::var_os(var)
            .map(PathBuf::from)
            .or_else(|| cuda_path.as_ref().map(|p| p.join(under_cuda)))
    };
    let cuda_include = dir("CUDA_INCLUDE_DIR", "include");
    let cuda_lib = dir("CUDA_LIB_DIR", if windows { "lib/x64" } else { "lib64" });
    let mut build = cc::Build::new();
    build.cpp(true).std("c++17").file("src/nn/trt/shim.cpp");
    if let Some(d) = env::var_os("TENSORRT_INCLUDE_DIR") {
        build.include(d);
    }
    if let Some(d) = &cuda_include {
        build.include(d);
    }
    build.compile("kosumi_engine_trt_shim");

    if let Some(d) = &cuda_lib {
        println!("cargo::rustc-link-search=native={}", d.display());
    }
    println!("cargo::rustc-link-lib=static=cudart_static");
    if !windows {
        for lib in ["dl", "rt", "pthread"] {
            println!("cargo::rustc-link-lib=dylib={lib}");
        }
    }
}
