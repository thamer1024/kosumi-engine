//! Checks that CUDA works here: opens GPU 0, compiles a kernel with NVRTC, runs it, and runs a
//! cuBLAS matrix product. The libraries are loaded when run, so `LD_LIBRARY_PATH` must name
//! the folders of `libnvrtc` and `libcublas` (DIFFERENCES.md).
//!
//! Usage: `cargo run --release --features cuda --example cuda_probe`

#[cfg(feature = "cuda")]
fn main() -> Result<(), Box<dyn std::error::Error>> {
    use cudarc::cublas::{CudaBlas, Gemm, GemmConfig, sys::cublasOperation_t};
    use cudarc::driver::{CudaContext, LaunchConfig, PushKernelArg};

    let ctx = CudaContext::new(0)?;
    println!("GPU 0: {}", ctx.name()?);
    let stream = ctx.default_stream();
    let ptx = cudarc::nvrtc::compile_ptx(
        "extern \"C\" __global__ void twice(float* x, int n) {
            int i = blockIdx.x * blockDim.x + threadIdx.x;
            if (i < n) x[i] *= 2.0f;
        }",
    )?;
    let twice = ctx.load_module(ptx)?.load_function("twice")?;
    let mut x = stream.clone_htod(&[1.0f32, 2.0, 3.0])?;
    let n = 3i32;
    let mut launch = stream.launch_builder(&twice);
    launch.arg(&mut x).arg(&n);
    // SAFETY: the kernel takes a float pointer and its length, as given.
    unsafe { launch.launch(LaunchConfig::for_num_elems(3)) }?;
    println!("NVRTC kernel: {:?}", stream.clone_dtoh(&x)?);

    // Column-major 2 × 2: a = [1 3; 2 4], b = identity, so c = a.
    let blas = CudaBlas::new(stream.clone())?;
    let a = stream.clone_htod(&[1.0f32, 2.0, 3.0, 4.0])?;
    let b = stream.clone_htod(&[1.0f32, 0.0, 0.0, 1.0])?;
    let mut c = stream.alloc_zeros::<f32>(4)?;
    let cfg = GemmConfig {
        transa: cublasOperation_t::CUBLAS_OP_N,
        transb: cublasOperation_t::CUBLAS_OP_N,
        m: 2,
        n: 2,
        k: 2,
        alpha: 1.0,
        lda: 2,
        ldb: 2,
        beta: 0.0,
        ldc: 2,
    };
    // SAFETY: the sizes match the buffers.
    unsafe { blas.gemm(cfg, &a, &b, &mut c) }?;
    println!("cuBLAS gemm: {:?}", stream.clone_dtoh(&c)?);
    Ok(())
}

#[cfg(not(feature = "cuda"))]
fn main() {
    eprintln!("build with --features cuda");
}
