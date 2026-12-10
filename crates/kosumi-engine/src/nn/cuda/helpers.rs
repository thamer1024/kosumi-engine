//! The host functions that launch KataGo's CUDA kernels: KataGo 1.18.1
//! `cpp/neuralnet/cudaandrocmhelpers.inc` (the `customCuda*` functions) and the launchers of
//! `cudaflashmma.cuh`, the CUDA path only.
//!
//! KataGo has one overload for `float` and one for `half`; here one function takes `half`, and
//! the buffers are device addresses ([`DevPtr`]), as KataGo passes raw pointers. KataGo's
//! `std::runtime_error` is an `Err`.

use std::sync::Arc;

use cudarc::driver::{CudaStream, LaunchConfig, PushKernelArg};

use super::kernels::Kernels;
use crate::nn::backend::BackendError;
use crate::nn::backend::err;

/// A device address, as KataGo's `float*` and `half*`. 0 is `NULL`.
pub(crate) type DevPtr = u64;

/// KataGo 1.18.1 `cpp/neuralnet/activations.h`.
pub(crate) const ACTIVATION_IDENTITY: i32 = 0;
/// KataGo 1.18.1 `cpp/neuralnet/activations.h`.
pub(crate) const ACTIVATION_RELU: i32 = 1;
/// KataGo 1.18.1 `cpp/neuralnet/activations.h`.
pub(crate) const ACTIVATION_MISH: i32 = 2;
/// KataGo 1.18.1 `cpp/neuralnet/activations.h`.
pub(crate) const ACTIVATION_SILU: i32 = 3;
/// KataGo 1.18.1 `cpp/neuralnet/activations.h`.
pub(crate) const ACTIVATION_MISH_SCALE8: i32 = 12;

/// KataGo 1.18.1 `cudaandrocmhelpers.inc` `targetNumThreads`.
const TARGET_NUM_THREADS: i32 = 512;
/// KataGo 1.18.1 `cudaandrocmhelpers.inc` `gpuWarpBlockMultiple`, CUDA's value.
const GPU_WARP_BLOCK_MULTIPLE: i32 = 32;
/// KataGo 1.18.1 `cudaandrocmhelpers.inc` `SPATIAL_RMSNORM_BLOCKS_PER_BATCH`.
const SPATIAL_RMSNORM_BLOCKS_PER_BATCH: i32 = 8;
/// KataGo 1.18.1 `cudaandrocmhelpers.h` `CUDA_SPATIAL_RMSNORM_SUMSQ_STRIDE`, the floats per
/// batch element of the sum-of-squares buffer of the spatial RMS norm.
pub(crate) const CUDA_SPATIAL_RMSNORM_SUMSQ_STRIDE: i32 = SPATIAL_RMSNORM_BLOCKS_PER_BATCH + 1;
/// KataGo 1.18.1 `cudaflashmma.cuh` `FMMA_BLOCK_Q`.
const FMMA_BLOCK_Q: i32 = 64;
/// KataGo 1.18.1 `cudaflashmma.cuh` `FMMA_NWARPS`.
const FMMA_NWARPS: i32 = 4;

/// One argument of a kernel, as the kernel declares it.
#[derive(Clone, Copy)]
enum Arg {
    /// A pointer.
    P(DevPtr),
    /// An `int`.
    I(i32),
    /// A `float`.
    F(f32),
}
use Arg::{F, I, P};

/// Grid or block dimensions, KataGo's `dim3`.
fn dim3(x: i32, y: i32, z: i32) -> (u32, u32, u32) {
    let u = |v: i32| u32::try_from(v).unwrap_or(0);
    (u(x), u(y), u(z))
}

/// Launches `name` on `stream`, KataGo's `name<<<grid, block, shared, stream>>>(args...)`.
fn launch(
    k: &Kernels,
    stream: &CudaStream,
    name: &str,
    grid: (u32, u32, u32),
    block: (u32, u32, u32),
    shared: i32,
    args: &[Arg],
) -> Result<(), BackendError> {
    let f = k.get(name);
    let mut b = stream.launch_builder(f);
    for a in args {
        match a {
            P(p) => b.arg(p),
            I(i) => b.arg(i),
            F(x) => b.arg(x),
        };
    }
    let cfg = LaunchConfig {
        grid_dim: grid,
        block_dim: block,
        shared_mem_bytes: u32::try_from(shared).unwrap_or(0),
    };
    // SAFETY: the arguments are those the kernel declares, in order (KataGo's launch), and the
    // buffers are the caller's, as large as KataGo's.
    unsafe { b.launch(cfg) }.map_err(err)?;
    Ok(())
}

/// The kernel's name for `float` or for `half`.
fn pick<'a>(half: bool, float_name: &'a str, half_name: &'a str) -> &'a str {
    if half { half_name } else { float_name }
}

/// KataGo 1.18.1 `cudaandrocmhelpers.inc` `checkBufferIndexFitsInt`.
fn check_buffer_index_fits_int(a: i64, b: i64, c: i64, what: &str) -> Result<(), BackendError> {
    let total = a * b * c;
    if total >= i64::from(i32::MAX) {
        return Err(err(format!(
            "{what}: total element count {total} exceeds the 32-bit index limit used by this kernel"
        )));
    }
    Ok(())
}

/// KataGo 1.18.1 `cudaandrocmhelpers.inc` `splitThreadsAcrossDim01`: (threads0, blocks0,
/// threads1, blocks1).
fn split_threads_across_dim01(dim0: i32, dim1: i32) -> (i32, i32, i32, i32) {
    if dim0 > TARGET_NUM_THREADS {
        let threads0 = TARGET_NUM_THREADS / 2;
        (threads0, (dim0 + threads0 - 1) / threads0, 1, dim1)
    } else if dim0 > TARGET_NUM_THREADS / 2 {
        (dim0, 1, 1, dim1)
    } else {
        let threads1 = TARGET_NUM_THREADS / dim0;
        (dim0, 1, threads1, (dim1 + threads1 - 1) / threads1)
    }
}

/// An error when `v` is over the grid's y and z limit, KataGo's `"...: nSize too large"`.
fn check_grid_limit(v: i32, what: &str) -> Result<(), BackendError> {
    if v > 65535 {
        return Err(err(format!("{what} too large")));
    }
    Ok(())
}

/// The kernel name's part for the activation, as KataGo's `if(activation == ...)` chains.
fn activation_part(activation: i32, what: &str) -> Result<&'static str, BackendError> {
    match activation {
        ACTIVATION_IDENTITY => Ok(""),
        ACTIVATION_RELU => Ok("Relu"),
        ACTIVATION_MISH => Ok("Mish"),
        ACTIVATION_SILU => Ok("Silu"),
        ACTIVATION_MISH_SCALE8 => Ok("MishScale8"),
        _ => Err(err(format!("{what}: unsupported activation"))),
    }
}

/// KataGo 1.18.1 `customCudaChannelConcat`.
#[expect(clippy::too_many_arguments, reason = "KataGo's arguments")]
#[cfg_attr(
    not(test),
    expect(
        dead_code,
        reason = "KataGo defines it but its CUDA host code does not call it"
    )
)]
pub(crate) fn channel_concat(
    k: &Kernels,
    s: &CudaStream,
    half: bool,
    in_a: DevPtr,
    in_b: DevPtr,
    out: DevPtr,
    chw_a: i32,
    chw_b: i32,
    n: i32,
) -> Result<(), BackendError> {
    check_buffer_index_fits_int(
        i64::from(n),
        i64::from(chw_a) + i64::from(chw_b),
        1,
        "customCudaChannelConcat",
    )?;
    let block = TARGET_NUM_THREADS;
    let blocks_a = (chw_a + block - 1) / block;
    let blocks_b = (chw_b + block - 1) / block;
    let name = pick(
        half,
        "channelConcatKernel<float>",
        "channelConcatKernel<half>",
    );
    let args = [
        P(in_a),
        P(in_b),
        P(out),
        I(chw_a),
        I(chw_b),
        I(blocks_a),
        I(blocks_b),
        I(n),
    ];
    launch(
        k,
        s,
        name,
        dim3(blocks_a + blocks_b, 1, 1),
        dim3(block, 1, 1),
        0,
        &args,
    )
}

/// KataGo 1.18.1 `customCudaChannel0ExtractNHWC`.
#[expect(clippy::too_many_arguments, reason = "KataGo's arguments")]
pub(crate) fn channel0_extract_nhwc(
    k: &Kernels,
    s: &CudaStream,
    half: bool,
    input: DevPtr,
    out: DevPtr,
    n: i32,
    hw: i32,
    c: i32,
) -> Result<(), BackendError> {
    let nhw = n * hw;
    let block = TARGET_NUM_THREADS;
    let name = pick(
        half,
        "extractChannel0KernelNHWC<float>",
        "extractChannel0KernelNHWC<half>",
    );
    let args = [P(input), P(out), I(nhw), I(c)];
    launch(
        k,
        s,
        name,
        dim3((nhw + block - 1) / block, 1, 1),
        dim3(block, 1, 1),
        0,
        &args,
    )
}

/// KataGo 1.18.1 `customCudaChannel0ExtractNCHW`.
#[expect(clippy::too_many_arguments, reason = "KataGo's arguments")]
pub(crate) fn channel0_extract_nchw(
    k: &Kernels,
    s: &CudaStream,
    half: bool,
    input: DevPtr,
    out: DevPtr,
    n: i32,
    c: i32,
    hw: i32,
) -> Result<(), BackendError> {
    let (hw_threads, hw_blocks, n_threads, n_blocks) = split_threads_across_dim01(hw, n);
    if n_blocks > 65535 {
        return Err(err(
            "customCudaChannel0ExtractNCHW: nSize too large given hwSize",
        ));
    }
    let name = pick(
        half,
        "extractChannel0KernelNCHW<float>",
        "extractChannel0KernelNCHW<half>",
    );
    let args = [P(input), P(out), I(n), I(c), I(hw)];
    let grid = dim3(hw_blocks, n_blocks, 1);
    launch(k, s, name, grid, dim3(hw_threads, n_threads, 1), 0, &args)
}

/// The checks the NCHW pooling launchers share, and their xy and c threads.
fn pool_nchw_threads(n: i32, c: i32, xy: i32, what: &str) -> Result<(i32, i32), BackendError> {
    check_grid_limit(n, &format!("{what}: nSize"))?;
    check_grid_limit(c, &format!("{what}: cSize"))?;
    check_buffer_index_fits_int(i64::from(n), i64::from(c), i64::from(xy), what)?;
    // Use up as many threads as possible along the xy dimension.
    let mut xy_threads = 1;
    while xy_threads < TARGET_NUM_THREADS && xy_threads < xy / 2 {
        xy_threads *= 2;
    }
    // Distribute the extra threads along the c dimension.
    let c_threads = if TARGET_NUM_THREADS < xy_threads {
        1
    } else {
        TARGET_NUM_THREADS / xy_threads
    };
    Ok((xy_threads, c_threads))
}

/// The checks the NHWC pooling launchers share, and their c and xy threads.
fn pool_nhwc_threads(n: i32, xy: i32, c: i32, what: &str) -> Result<(i32, i32), BackendError> {
    check_grid_limit(n, &format!("{what}: nSize"))?;
    check_grid_limit(c, &format!("{what}: cSize"))?;
    check_buffer_index_fits_int(i64::from(n), i64::from(xy), i64::from(c), what)?;
    // Use up to two warps worth of threads along the channel dimension, which is the most
    // compact.
    let mut c_threads = 1;
    while c_threads < 64 && c_threads < c / 2 {
        c_threads *= 2;
    }
    // Distribute the extra threads to perform parallel reduction along the xy dimension.
    let xy_threads = if TARGET_NUM_THREADS < c_threads {
        1
    } else {
        TARGET_NUM_THREADS / c_threads
    };
    Ok((c_threads, xy_threads))
}

/// The shared memory elements of the global pooling kernels: one per thread, a power of two
/// from 128 (KataGo's).
fn gpool_shared_mem_elts(threads: i32) -> i32 {
    let mut elts = 128;
    while elts < threads {
        elts *= 2;
    }
    elts
}

/// The size of a `float`, for shared memory sizes.
const FLOAT_BYTES: i32 = 4;

/// KataGo 1.18.1 `customCudaPoolRowsSumNCHW`.
#[expect(clippy::too_many_arguments, reason = "KataGo's arguments")]
pub(crate) fn pool_rows_sum_nchw(
    k: &Kernels,
    s: &CudaStream,
    input: DevPtr,
    out: DevPtr,
    n: i32,
    c: i32,
    xy: i32,
    scale_sum: f32,
) -> Result<(), BackendError> {
    let (xy_threads, c_threads) = pool_nchw_threads(n, c, xy, "customCudaPoolRowsSumNCHW")?;
    let c_blocks = (c + c_threads - 1) / c_threads;
    let shared = FLOAT_BYTES * c_threads * xy_threads;
    let args = [P(input), P(out), I(c), I(xy), F(scale_sum)];
    let (grid, block) = (dim3(1, c_blocks, n), dim3(xy_threads, c_threads, 1));
    launch(k, s, "sumChannelsNCHWKernel", grid, block, shared, &args)
}

/// KataGo 1.18.1 `customCudaValueHeadPoolNCHW`.
#[expect(clippy::too_many_arguments, reason = "KataGo's arguments")]
pub(crate) fn value_head_pool_nchw(
    k: &Kernels,
    s: &CudaStream,
    input: DevPtr,
    out: DevPtr,
    n: i32,
    c: i32,
    xy: i32,
    mask_sum: DevPtr,
) -> Result<(), BackendError> {
    let (xy_threads, c_threads) = pool_nchw_threads(n, c, xy, "customCudaValueHeadPoolNCHW")?;
    let c_blocks = (c + c_threads - 1) / c_threads;
    let shared = FLOAT_BYTES * c_threads * xy_threads;
    let args = [P(input), P(out), I(n), I(c), I(xy), P(mask_sum)];
    let (grid, block) = (dim3(1, c_blocks, n), dim3(xy_threads, c_threads, 1));
    launch(
        k,
        s,
        "valueHeadPoolChannelsNCHWKernel",
        grid,
        block,
        shared,
        &args,
    )
}

/// KataGo 1.18.1 `customCudaPoolRowsGPoolNCHW`. `mask` 0 is KataGo's `NULL`.
#[expect(clippy::too_many_arguments, reason = "KataGo's arguments")]
pub(crate) fn pool_rows_gpool_nchw(
    k: &Kernels,
    s: &CudaStream,
    half: bool,
    input: DevPtr,
    out: DevPtr,
    n: i32,
    c: i32,
    xy: i32,
    mask: DevPtr,
    mask_sum: DevPtr,
) -> Result<(), BackendError> {
    let (xy_threads, c_threads) = pool_nchw_threads(n, c, xy, "customCudaPoolRowsGPoolNCHW")?;
    let c_blocks = (c + c_threads - 1) / c_threads;
    // One shared memory spot per thread, doubled for both sum and max.
    let elts = gpool_shared_mem_elts(c_threads * xy_threads);
    let shared = FLOAT_BYTES * elts * 2;
    let (grid, block) = (dim3(1, c_blocks, n), dim3(xy_threads, c_threads, 1));
    if mask != 0 {
        let name = pick(
            half,
            "gPoolChannelsNCHWMaskKernel",
            "gPoolChannelsNCHWHalfMaskKernel",
        );
        let args = [P(input), P(out), I(c), I(xy), P(mask), P(mask_sum), I(elts)];
        launch(k, s, name, grid, block, shared, &args)
    } else {
        let name = pick(
            half,
            "gPoolChannelsNCHWKernel",
            "gPoolChannelsNCHWHalfKernel",
        );
        let args = [P(input), P(out), I(c), I(xy), P(mask_sum), I(elts)];
        launch(k, s, name, grid, block, shared, &args)
    }
}

/// KataGo 1.18.1 `customCudaPoolRowsSumNHWC`.
#[expect(clippy::too_many_arguments, reason = "KataGo's arguments")]
#[expect(
    dead_code,
    reason = "KataGo defines it but its CUDA host code does not call it"
)]
pub(crate) fn pool_rows_sum_nhwc(
    k: &Kernels,
    s: &CudaStream,
    input: DevPtr,
    out: DevPtr,
    n: i32,
    xy: i32,
    c: i32,
    scale_sum: f32,
) -> Result<(), BackendError> {
    let (c_threads, xy_threads) = pool_nhwc_threads(n, xy, c, "customCudaPoolRowsSumNHWC")?;
    let c_blocks = (c + c_threads - 1) / c_threads;
    let shared = FLOAT_BYTES * c_threads * xy_threads;
    let args = [P(input), P(out), I(xy), I(c), F(scale_sum)];
    let (grid, block) = (dim3(c_blocks, 1, n), dim3(c_threads, xy_threads, 1));
    launch(k, s, "sumChannelsNHWCKernel", grid, block, shared, &args)
}

/// KataGo 1.18.1 `customCudaValueHeadPoolNHWC`.
#[expect(clippy::too_many_arguments, reason = "KataGo's arguments")]
pub(crate) fn value_head_pool_nhwc(
    k: &Kernels,
    s: &CudaStream,
    input: DevPtr,
    out: DevPtr,
    n: i32,
    xy: i32,
    c: i32,
    mask_sum: DevPtr,
) -> Result<(), BackendError> {
    let (c_threads, xy_threads) = pool_nhwc_threads(n, xy, c, "customCudaValueHeadPoolNHWC")?;
    let c_blocks = (c + c_threads - 1) / c_threads;
    let shared = FLOAT_BYTES * c_threads * xy_threads;
    let args = [P(input), P(out), I(n), I(xy), I(c), P(mask_sum)];
    let (grid, block) = (dim3(c_blocks, 1, n), dim3(c_threads, xy_threads, 1));
    launch(
        k,
        s,
        "valueHeadPoolChannelsNHWCKernel",
        grid,
        block,
        shared,
        &args,
    )
}

/// KataGo 1.18.1 `customCudaPoolRowsGPoolNHWC`. `mask` 0 is KataGo's `NULL`.
#[expect(clippy::too_many_arguments, reason = "KataGo's arguments")]
pub(crate) fn pool_rows_gpool_nhwc(
    k: &Kernels,
    s: &CudaStream,
    half: bool,
    input: DevPtr,
    out: DevPtr,
    n: i32,
    xy: i32,
    c: i32,
    mask: DevPtr,
    mask_sum: DevPtr,
) -> Result<(), BackendError> {
    let (c_threads, xy_threads) = pool_nhwc_threads(n, xy, c, "customCudaPoolRowsGPoolNHWC")?;
    let c_blocks = (c + c_threads - 1) / c_threads;
    let elts = gpool_shared_mem_elts(c_threads * xy_threads);
    let shared = FLOAT_BYTES * elts * 2;
    let (grid, block) = (dim3(c_blocks, 1, n), dim3(c_threads, xy_threads, 1));
    if mask != 0 {
        let name = pick(
            half,
            "gPoolChannelsNHWCMaskKernel",
            "gPoolChannelsNHWCHalfMaskKernel",
        );
        let args = [P(input), P(out), I(xy), I(c), P(mask), P(mask_sum), I(elts)];
        launch(k, s, name, grid, block, shared, &args)
    } else {
        let name = pick(
            half,
            "gPoolChannelsNHWCKernel",
            "gPoolChannelsNHWCHalfKernel",
        );
        let args = [P(input), P(out), I(xy), I(c), P(mask_sum), I(elts)];
        launch(k, s, name, grid, block, shared, &args)
    }
}

/// A one-dimensional launch of `targetNumThreads` threads a block over `n` elements.
fn launch_1d(
    k: &Kernels,
    s: &CudaStream,
    name: &str,
    n: i32,
    args: &[Arg],
) -> Result<(), BackendError> {
    let block = TARGET_NUM_THREADS;
    launch(
        k,
        s,
        name,
        dim3((n + block - 1) / block, 1, 1),
        dim3(block, 1, 1),
        0,
        args,
    )
}

/// KataGo 1.18.1 `customCudaCopyToHalf`.
pub(crate) fn copy_to_half(
    k: &Kernels,
    s: &CudaStream,
    input: DevPtr,
    out: DevPtr,
    n: i32,
) -> Result<(), BackendError> {
    launch_1d(k, s, "copyToHalfKernel", n, &[P(input), P(out), I(n)])
}

/// KataGo 1.18.1 `customCudaCopyFromHalf`.
pub(crate) fn copy_from_half(
    k: &Kernels,
    s: &CudaStream,
    input: DevPtr,
    out: DevPtr,
    n: i32,
) -> Result<(), BackendError> {
    launch_1d(k, s, "copyFromHalfKernel", n, &[P(input), P(out), I(n)])
}

/// KataGo 1.18.1 `customCudaAddTensorInplace`.
#[expect(
    dead_code,
    reason = "used only by KataGo's MIOpen (HIP) convolution path"
)]
pub(crate) fn add_tensor_inplace(
    k: &Kernels,
    s: &CudaStream,
    half: bool,
    buf: DevPtr,
    biases: DevPtr,
    n: i32,
) -> Result<(), BackendError> {
    let name = pick(half, "addTensorInplaceKernel", "addTensorInplaceHalfKernel");
    launch_1d(k, s, name, n, &[P(buf), P(biases), I(n)])
}

/// KataGo 1.18.1 `customCudaAddCBiasInplaceNC` (`sharedAddCBiasInplaceNC`).
#[expect(clippy::too_many_arguments, reason = "KataGo's arguments")]
pub(crate) fn add_c_bias_inplace_nc(
    k: &Kernels,
    s: &CudaStream,
    half: bool,
    buf: DevPtr,
    biases: DevPtr,
    n: i32,
    c: i32,
    activation: i32,
) -> Result<(), BackendError> {
    let (c_threads, c_blocks, n_threads, n_blocks) = split_threads_across_dim01(c, n);
    if n_blocks > 65535 {
        return Err(err(
            "customCudaAddCBiasInplaceNC: nSize too large given cSize",
        ));
    }
    let act = activation_part(activation, "customCudaAddCBiasInplaceNC")?;
    let name = format!(
        "addCBiasInplaceNC{}Kernel{act}",
        if half { "Half" } else { "" }
    );
    let (grid, block) = (dim3(c_blocks, n_blocks, 1), dim3(c_threads, n_threads, 1));
    launch(
        k,
        s,
        &name,
        grid,
        block,
        0,
        &[P(buf), P(biases), I(n), I(c)],
    )
}

/// KataGo 1.18.1 `customCudaAddNCBiasInplaceNCHW` (`sharedAddNCBiasInplaceNCHW`).
#[expect(clippy::too_many_arguments, reason = "KataGo's arguments")]
pub(crate) fn add_nc_bias_inplace_nchw(
    k: &Kernels,
    s: &CudaStream,
    half: bool,
    buf: DevPtr,
    biases: DevPtr,
    n: i32,
    c: i32,
    xy: i32,
) -> Result<(), BackendError> {
    let what = "customCudaAddNCBiasInplaceNCHW";
    check_grid_limit(n, &format!("{what}: nSize"))?;
    check_grid_limit(c, &format!("{what}: cSize"))?;
    check_buffer_index_fits_int(i64::from(n), i64::from(c), i64::from(xy), what)?;
    let (s_threads, s_blocks, c_threads, c_blocks) = split_threads_across_dim01(xy, c);
    let name = pick(
        half,
        "addNCBiasInplaceNCHWKernel",
        "addNCBiasInplaceNCHWHalfKernel",
    );
    let (grid, block) = (dim3(s_blocks, c_blocks, n), dim3(s_threads, c_threads, 1));
    launch(
        k,
        s,
        name,
        grid,
        block,
        0,
        &[P(buf), P(biases), I(c), I(xy)],
    )
}

/// KataGo 1.18.1 `customCudaAddNCBiasInplaceNHWC` (`sharedAddNCBiasInplaceNHWC`).
#[expect(clippy::too_many_arguments, reason = "KataGo's arguments")]
pub(crate) fn add_nc_bias_inplace_nhwc(
    k: &Kernels,
    s: &CudaStream,
    half: bool,
    buf: DevPtr,
    biases: DevPtr,
    n: i32,
    xy: i32,
    c: i32,
) -> Result<(), BackendError> {
    let what = "customCudaAddNCBiasInplaceNHWC";
    check_grid_limit(n, &format!("{what}: nSize"))?;
    check_grid_limit(xy, &format!("{what}: xySize"))?;
    check_buffer_index_fits_int(i64::from(n), i64::from(xy), i64::from(c), what)?;
    let (c_threads, c_blocks, s_threads, s_blocks) = split_threads_across_dim01(c, xy);
    let name = pick(
        half,
        "addNCBiasInplaceNHWCKernel",
        "addNCBiasInplaceNHWCHalfKernel",
    );
    let (grid, block) = (dim3(c_blocks, s_blocks, n), dim3(c_threads, s_threads, 1));
    launch(
        k,
        s,
        name,
        grid,
        block,
        0,
        &[P(buf), P(biases), I(xy), I(c)],
    )
}

/// The tensors of a scale-and-bias launch: KataGo's `in`, `out`, `scale`, `biases` and `mask`
/// (0 for `NULL`).
#[derive(Clone, Copy)]
pub(crate) struct ScaleBiasBufs {
    /// The input.
    pub(crate) input: DevPtr,
    /// The output, which may be the input.
    pub(crate) out: DevPtr,
    /// One scale for each channel.
    pub(crate) scale: DevPtr,
    /// One bias for each channel.
    pub(crate) biases: DevPtr,
    /// The board mask, or 0.
    pub(crate) mask: DevPtr,
}

/// The kernel name of `applyCScaleBias`, KataGo's `if` chains of `sharedApplyCScaleBias*`.
fn c_scale_bias_name(
    layout: &str,
    activation: i32,
    masked: bool,
    half: bool,
) -> Result<String, BackendError> {
    let what = format!("customCudaApplyCScaleBias{layout}");
    let act = activation_part(activation, &what)?;
    Ok(format!(
        "applyCScaleBias{layout}{act}{}{}Kernel",
        if masked { "Mask" } else { "" },
        if half { "Half" } else { "" }
    ))
}

/// The arguments of `applyCScaleBias*Kernel`, with the mask when there is one.
fn c_scale_bias_args(b: ScaleBiasBufs, size0: i32, size1: i32) -> Vec<Arg> {
    let mut args = vec![P(b.input), P(b.out), P(b.scale), P(b.biases)];
    if b.mask != 0 {
        args.push(P(b.mask));
    }
    args.extend([I(size0), I(size1)]);
    args
}

/// KataGo 1.18.1 `customCudaApplyCScaleBiasNCHW` (`sharedApplyCScaleBiasNCHW`).
#[expect(clippy::too_many_arguments, reason = "KataGo's arguments")]
pub(crate) fn apply_c_scale_bias_nchw(
    k: &Kernels,
    s: &CudaStream,
    half: bool,
    b: ScaleBiasBufs,
    n: i32,
    c: i32,
    xy: i32,
    activation: i32,
) -> Result<(), BackendError> {
    let what = "customCudaApplyCScaleBiasNCHW";
    check_grid_limit(n, &format!("{what}: nSize"))?;
    check_grid_limit(c, &format!("{what}: cSize"))?;
    check_buffer_index_fits_int(i64::from(n), i64::from(c), i64::from(xy), what)?;
    let (s_threads, s_blocks, c_threads, c_blocks) = split_threads_across_dim01(xy, c);
    let name = c_scale_bias_name("NCHW", activation, b.mask != 0, half)?;
    let (grid, block) = (dim3(s_blocks, c_blocks, n), dim3(s_threads, c_threads, 1));
    launch(k, s, &name, grid, block, 0, &c_scale_bias_args(b, c, xy))
}

/// KataGo 1.18.1 `customCudaApplyCScaleBiasNHWC` (`sharedApplyCScaleBiasNHWC`).
#[expect(clippy::too_many_arguments, reason = "KataGo's arguments")]
pub(crate) fn apply_c_scale_bias_nhwc(
    k: &Kernels,
    s: &CudaStream,
    half: bool,
    b: ScaleBiasBufs,
    n: i32,
    xy: i32,
    c: i32,
    activation: i32,
) -> Result<(), BackendError> {
    let what = "customCudaApplyCScaleBiasNHWC";
    check_grid_limit(n, &format!("{what}: nSize"))?;
    check_grid_limit(xy, &format!("{what}: xySize"))?;
    check_buffer_index_fits_int(i64::from(n), i64::from(xy), i64::from(c), what)?;
    let (c_threads, c_blocks, s_threads, s_blocks) = split_threads_across_dim01(c, xy);
    let name = c_scale_bias_name("NHWC", activation, b.mask != 0, half)?;
    let (grid, block) = (dim3(c_blocks, s_blocks, n), dim3(c_threads, s_threads, 1));
    launch(k, s, &name, grid, block, 0, &c_scale_bias_args(b, xy, c))
}

/// The shape of a RoPE launch: KataGo's `batchSize`, `seqLen`, heads, `qHeadDim` and
/// `numPairs`.
#[derive(Clone, Copy)]
pub(crate) struct RopeShape {
    /// The batch size.
    pub(crate) batch: i32,
    /// The board positions (`seqLen`).
    pub(crate) seq_len: i32,
    /// The heads of the buffer (`numBufHeads`, or `numHeads` for the fused launchers).
    pub(crate) num_heads: i32,
    /// The key and value heads.
    pub(crate) num_kv_heads: i32,
    /// The channels of a query head.
    pub(crate) q_head_dim: i32,
    /// The rotated pairs of a head.
    pub(crate) num_pairs: i32,
}

/// The threads of a RoPE launch: one per head and pair, rounded up to a warp.
fn rope_threads(sh: RopeShape, what: &str, heads_name: &str) -> Result<i32, BackendError> {
    let total_hp = sh.num_heads * sh.num_pairs;
    // The kernel maps one thread per (head,pair) within a single block (no grid-stride loop),
    // so totalHP must fit in one block.
    if total_hp > 1024 {
        return Err(err(format!(
            "{what}: {heads_name}*numPairs ({total_hp}) exceeds the 1024 threads/block limit"
        )));
    }
    Ok((total_hp + 31) / 32 * 32)
}

/// KataGo 1.18.1 `customCudaApplyRoPE`.
#[expect(clippy::too_many_arguments, reason = "KataGo's arguments")]
pub(crate) fn apply_rope(
    k: &Kernels,
    s: &CudaStream,
    half: bool,
    buf: DevPtr,
    cos_table: DevPtr,
    sin_table: DevPtr,
    sh: RopeShape,
    learnable_rope: bool,
) -> Result<(), BackendError> {
    let threads = rope_threads(sh, "customCudaApplyRoPE", "numBufHeads")?;
    let total_dim = sh.num_heads * sh.q_head_dim;
    let name = pick(half, "applyRoPEKernel", "applyRoPEHalfKernel");
    let args = [
        P(buf),
        P(cos_table),
        P(sin_table),
        I(sh.batch),
        I(sh.seq_len),
        I(sh.num_heads),
        I(sh.num_kv_heads),
        I(sh.q_head_dim),
        I(total_dim),
        I(sh.num_pairs),
        I(i32::from(learnable_rope)),
    ];
    let grid = dim3(sh.seq_len, sh.batch, 1);
    launch(k, s, name, grid, dim3(threads, 1, 1), 0, &args)
}

/// KataGo 1.18.1 `customCudaApplyRoPELearnableRecompute`.
pub(crate) fn apply_rope_learnable_recompute(
    k: &Kernels,
    s: &CudaStream,
    half: bool,
    buf: DevPtr,
    freqs: DevPtr,
    sh: RopeShape,
    nn_x_len: i32,
) -> Result<(), BackendError> {
    let what = "customCudaApplyRoPELearnableRecompute";
    let threads = rope_threads(sh, what, "numBufHeads")?;
    let total_dim = sh.num_heads * sh.q_head_dim;
    let name = pick(
        half,
        "applyRoPELearnableRecomputeKernel",
        "applyRoPELearnableRecomputeHalfKernel",
    );
    let args = [
        P(buf),
        P(freqs),
        I(sh.batch),
        I(sh.seq_len),
        I(sh.num_heads),
        I(sh.num_kv_heads),
        I(sh.q_head_dim),
        I(total_dim),
        I(sh.num_pairs),
        I(nn_x_len),
    ];
    let grid = dim3(sh.seq_len, sh.batch, 1);
    launch(k, s, name, grid, dim3(threads, 1, 1), 0, &args)
}

/// The check of the fused Q and K RoPE launchers.
fn check_rope_qk_heads(sh: RopeShape) -> Result<(), BackendError> {
    // The fused Q+K kernels only rotate every K head when numHeads is a whole multiple of
    // numKVHeads. Other GQA ratios must use the separate single-buffer launchers.
    if sh.num_heads % sh.num_kv_heads != 0 {
        return Err(err(
            "fused RoPE QK launchers require numHeads divisible by numKVHeads",
        ));
    }
    Ok(())
}

/// KataGo 1.18.1 `customCudaApplyRoPEQK`.
#[expect(clippy::too_many_arguments, reason = "KataGo's arguments")]
pub(crate) fn apply_rope_qk(
    k: &Kernels,
    s: &CudaStream,
    half: bool,
    q_buf: DevPtr,
    k_buf: DevPtr,
    cos_table: DevPtr,
    sin_table: DevPtr,
    sh: RopeShape,
    q_stride: i32,
    kv_stride: i32,
    learnable_rope: bool,
) -> Result<(), BackendError> {
    check_rope_qk_heads(sh)?;
    let threads = rope_threads(sh, "customCudaApplyRoPEQK", "numHeads")?;
    let name = pick(half, "applyRoPEQKKernel", "applyRoPEQKHalfKernel");
    let args = [
        P(q_buf),
        P(k_buf),
        P(cos_table),
        P(sin_table),
        I(sh.batch),
        I(sh.seq_len),
        I(sh.num_heads),
        I(sh.num_kv_heads),
        I(sh.q_head_dim),
        I(q_stride),
        I(kv_stride),
        I(sh.num_pairs),
        I(i32::from(learnable_rope)),
    ];
    let grid = dim3(sh.seq_len, sh.batch, 1);
    launch(k, s, name, grid, dim3(threads, 1, 1), 0, &args)
}

/// KataGo 1.18.1 `customCudaApplyRoPEQKLearnableRecompute`.
#[expect(clippy::too_many_arguments, reason = "KataGo's arguments")]
pub(crate) fn apply_rope_qk_learnable_recompute(
    k: &Kernels,
    s: &CudaStream,
    half: bool,
    q_buf: DevPtr,
    k_buf: DevPtr,
    freqs: DevPtr,
    sh: RopeShape,
    q_stride: i32,
    kv_stride: i32,
    nn_x_len: i32,
) -> Result<(), BackendError> {
    check_rope_qk_heads(sh)?;
    let what = "customCudaApplyRoPEQKLearnableRecompute";
    let threads = rope_threads(sh, what, "numHeads")?;
    let name = pick(
        half,
        "applyRoPEQKLearnableRecomputeKernel",
        "applyRoPEQKLearnableRecomputeHalfKernel",
    );
    let args = [
        P(q_buf),
        P(k_buf),
        P(freqs),
        I(sh.batch),
        I(sh.seq_len),
        I(sh.num_heads),
        I(sh.num_kv_heads),
        I(sh.q_head_dim),
        I(q_stride),
        I(kv_stride),
        I(sh.num_pairs),
        I(nn_x_len),
    ];
    let grid = dim3(sh.seq_len, sh.batch, 1);
    launch(k, s, name, grid, dim3(threads, 1, 1), 0, &args)
}

/// The tensors and shape of an attention launch: KataGo's `Q`, `K`, `V`, `mask`, `output`,
/// `batchSize`, `seqLen`, heads and head sizes.
#[derive(Clone, Copy)]
pub(crate) struct AttentionArgs {
    /// The queries.
    pub(crate) q: DevPtr,
    /// The keys.
    pub(crate) k: DevPtr,
    /// The values.
    pub(crate) v: DevPtr,
    /// The board mask, or 0.
    pub(crate) mask: DevPtr,
    /// The output.
    pub(crate) output: DevPtr,
    /// The batch size.
    pub(crate) batch: i32,
    /// The board positions.
    pub(crate) seq_len: i32,
    /// The query heads.
    pub(crate) num_heads: i32,
    /// The key and value heads.
    pub(crate) num_kv_heads: i32,
    /// The channels of a query (and key) head.
    pub(crate) q_head_dim: i32,
    /// The channels of a value head.
    pub(crate) v_head_dim: i32,
}

/// KataGo 1.18.1 `cudaflashmma.cuh` `flashAttentionMmaSupportsShape`.
pub(crate) fn flash_attention_mma_supports_shape(
    num_heads: i32,
    num_kv_heads: i32,
    q_head_dim: i32,
    v_head_dim: i32,
) -> bool {
    q_head_dim == v_head_dim
        && (q_head_dim == 32 || q_head_dim == 64)
        && num_heads > 0
        && num_kv_heads > 0
        && num_heads % num_kv_heads == 0
        && num_heads <= 65535
        // The kernel's GQA head mapping computes h * numKVHeads in int.
        && i64::from(num_heads) * i64::from(num_kv_heads) <= i64::from(i32::MAX)
}

/// KataGo 1.18.1 `cudaflashmma.cuh` `flashAttentionMmaSupportedOnCurrentDevice`: whether the
/// loaded kernels have their sm_80 bodies, by running the probe kernel.
pub(crate) fn flash_attention_mma_supported(k: &Kernels, s: &Arc<CudaStream>) -> bool {
    let probe = || -> Result<bool, BackendError> {
        let flag = s.alloc_zeros::<i32>(1).map_err(err)?;
        let f = k.get("flashmma::flashAttentionMmaSupportProbeKernel");
        let mut b = s.launch_builder(f);
        b.arg(&flag);
        // SAFETY: the probe writes one int to `flag`.
        unsafe {
            b.launch(LaunchConfig {
                grid_dim: (1, 1, 1),
                block_dim: (1, 1, 1),
                shared_mem_bytes: 0,
            })
        }
        .map_err(err)?;
        Ok(s.clone_dtoh(&flag).map_err(err)?.first() == Some(&1))
    };
    probe().unwrap_or(false)
}

/// KataGo 1.18.1 `customCudaFlashAttentionMma` (`launchFlashAttentionMma`): `Ok(false)` when
/// the shape, strides or alignment are unsupported, for the caller to fall back.
pub(crate) fn flash_attention_mma(
    k: &Kernels,
    s: &CudaStream,
    a: AttentionArgs,
    q_stride: i32,
    kv_stride: i32,
) -> Result<bool, BackendError> {
    if !flash_attention_mma_supports_shape(a.num_heads, a.num_kv_heads, a.q_head_dim, a.v_head_dim)
        || a.batch <= 0
        || a.seq_len <= 0
        || a.batch > 65535
        || q_stride < a.num_heads * a.q_head_dim
        || kv_stride < a.num_kv_heads * a.q_head_dim
        // Vectorized (16-byte) global loads and stores need aligned bases and row strides.
        || (a.q | a.k | a.v | a.output) & 15 != 0
        || q_stride % 8 != 0
        || kv_stride % 8 != 0
    {
        return Ok(false);
    }
    #[expect(clippy::cast_precision_loss, reason = "KataGo's (float)qHeadDim")]
    let scale = 1.0 / (a.q_head_dim as f32).sqrt();
    let name = if a.q_head_dim == 32 {
        "flashmma::flashAttentionMmaKernel<32>"
    } else {
        "flashmma::flashAttentionMmaKernel<64>"
    };
    let grid = dim3(
        (a.seq_len + FMMA_BLOCK_Q - 1) / FMMA_BLOCK_Q,
        a.num_heads,
        a.batch,
    );
    let args = [
        P(a.q),
        P(a.k),
        P(a.v),
        P(a.mask),
        P(a.output),
        I(a.seq_len),
        I(a.num_heads),
        I(a.num_kv_heads),
        F(scale),
        I(q_stride),
        I(kv_stride),
    ];
    launch(k, s, name, grid, dim3(FMMA_NWARPS * 32, 1, 1), 0, &args)?;
    Ok(true)
}

/// KataGo 1.18.1 `customCudaFlashAttention` (`FA_LAUNCH_FLOAT` and `FA_LAUNCH_HALF`).
pub(crate) fn flash_attention(
    k: &Kernels,
    s: &CudaStream,
    half: bool,
    a: AttentionArgs,
) -> Result<(), BackendError> {
    if a.batch * a.num_heads > 65535 {
        return Err(err(
            "customCudaFlashAttention: batchSize * numHeads too large",
        ));
    }
    #[expect(clippy::cast_precision_loss, reason = "KataGo's (float)qHeadDim")]
    let scale = 1.0 / (a.q_head_dim as f32).sqrt();
    // Only the head size pairs that stay under the register cap on every architecture are
    // instantiated (KataGo's comment).
    if !matches!(
        (a.q_head_dim, a.v_head_dim),
        (32, 32) | (32, 16) | (64, 64) | (64, 32) | (32, 64)
    ) {
        return Err(err(
            "customCudaFlashAttention: unsupported (qHeadDim,vHeadDim) combination",
        ));
    }
    const BLOCK_Q: i32 = 128;
    const BLOCK_KV: i32 = 32;
    const Q_PER_THREAD: i32 = 1;
    let name = format!(
        "flashAttentionKernel{}<{}, {}, {BLOCK_Q}, {BLOCK_KV}, {Q_PER_THREAD}>",
        if half { "Half" } else { "Float" },
        a.q_head_dim,
        a.v_head_dim
    );
    let total_q_per_block = BLOCK_Q * Q_PER_THREAD;
    let grid = dim3(
        (a.seq_len + total_q_per_block - 1) / total_q_per_block,
        a.batch * a.num_heads,
        1,
    );
    let args = [
        P(a.q),
        P(a.k),
        P(a.v),
        P(a.mask),
        P(a.output),
        I(a.seq_len),
        I(a.num_heads),
        I(a.num_kv_heads),
        F(scale),
    ];
    launch(k, s, &name, grid, dim3(BLOCK_Q, 1, 1), 0, &args)
}

/// KataGo 1.18.1 `customCudaMaskToAttnBiasFull`.
#[expect(
    dead_code,
    reason = "used only by KataGo's cuDNN SDPA path, not built (NO_CUDNN_SDPA)"
)]
pub(crate) fn mask_to_attn_bias_full(
    k: &Kernels,
    s: &CudaStream,
    half: bool,
    mask: DevPtr,
    out_bias: DevPtr,
    batch: i32,
    seq_len: i32,
) -> Result<(), BackendError> {
    if batch <= 0 || seq_len <= 0 {
        return Ok(());
    }
    let threads = 128;
    let name = pick(
        half,
        "maskToAttnBiasFullKernel",
        "maskToAttnBiasFullHalfKernel",
    );
    let grid = dim3((seq_len + threads - 1) / threads, seq_len, batch);
    let args = [P(mask), P(out_bias), I(seq_len)];
    launch(k, s, name, grid, dim3(threads, 1, 1), 0, &args)
}

/// KataGo 1.18.1 `customCudaSwiGLU`.
pub(crate) fn swiglu(
    k: &Kernels,
    s: &CudaStream,
    half: bool,
    a: DevPtr,
    b: DevPtr,
    out: DevPtr,
    size: i32,
) -> Result<(), BackendError> {
    if size <= 0 {
        return Ok(());
    }
    let args = [P(a), P(b), P(out), I(size)];
    if !half {
        return launch_1d(k, s, "swiGLUKernel", size, &args);
    }
    const ELTS_PER_THREAD: i32 = 4; // half2 pairs per thread
    let threads = 256;
    let pair_count = size >> 1;
    // At least one block, so the odd-size tail still gets one.
    let blocks =
        ((pair_count + threads * ELTS_PER_THREAD - 1) / (threads * ELTS_PER_THREAD)).max(1);
    let name = "swiGLUHalfStrideKernel<4>";
    launch(
        k,
        s,
        name,
        dim3(blocks, 1, 1),
        dim3(threads, 1, 1),
        0,
        &args,
    )
}

/// KataGo 1.18.1 `customCudaMaskedResidualAddNCHW`.
#[expect(clippy::too_many_arguments, reason = "KataGo's arguments")]
#[expect(
    dead_code,
    reason = "KataGo defines it but its CUDA host code does not call it"
)]
pub(crate) fn masked_residual_add_nchw(
    k: &Kernels,
    s: &CudaStream,
    half: bool,
    trunk: DevPtr,
    residual: DevPtr,
    mask: DevPtr,
    n: i32,
    c: i32,
    xy: i32,
) -> Result<(), BackendError> {
    let what = "customCudaMaskedResidualAddNCHW";
    check_grid_limit(n, &format!("{what}: nSize"))?;
    check_buffer_index_fits_int(i64::from(n), i64::from(c), i64::from(xy), what)?;
    let (xy_threads, xy_blocks, c_threads, c_blocks) = split_threads_across_dim01(xy, c);
    let name = pick(
        half,
        "maskedResidualAddNCHWKernel",
        "maskedResidualAddNCHWHalfKernel",
    );
    let (grid, block) = (dim3(xy_blocks, c_blocks, n), dim3(xy_threads, c_threads, 1));
    launch(
        k,
        s,
        name,
        grid,
        block,
        0,
        &[P(trunk), P(residual), P(mask), I(c), I(xy)],
    )
}

/// KataGo 1.18.1 `customCudaMaskedResidualAddNHWC`.
#[expect(clippy::too_many_arguments, reason = "KataGo's arguments")]
pub(crate) fn masked_residual_add_nhwc(
    k: &Kernels,
    s: &CudaStream,
    half: bool,
    trunk: DevPtr,
    residual: DevPtr,
    mask: DevPtr,
    n: i32,
    xy: i32,
    c: i32,
) -> Result<(), BackendError> {
    let what = "customCudaMaskedResidualAddNHWC";
    check_grid_limit(n, &format!("{what}: nSize"))?;
    check_buffer_index_fits_int(i64::from(n), i64::from(xy), i64::from(c), what)?;
    let (c_threads, c_blocks, xy_threads, xy_blocks) = split_threads_across_dim01(c, xy);
    let name = pick(
        half,
        "maskedResidualAddNHWCKernel",
        "maskedResidualAddNHWCHalfKernel",
    );
    let (grid, block) = (dim3(c_blocks, xy_blocks, n), dim3(c_threads, xy_threads, 1));
    launch(
        k,
        s,
        name,
        grid,
        block,
        0,
        &[P(trunk), P(residual), P(mask), I(xy), I(c)],
    )
}

/// The tensors of an RMS norm launch: KataGo's `in` (or `trunk`), `out`, `gamma`, `beta` and
/// `mask`.
#[derive(Clone, Copy)]
pub(crate) struct RmsNormBufs {
    /// The input.
    pub(crate) input: DevPtr,
    /// The output.
    pub(crate) out: DevPtr,
    /// The scales.
    pub(crate) gamma: DevPtr,
    /// The biases.
    pub(crate) beta: DevPtr,
    /// The board mask.
    pub(crate) mask: DevPtr,
}

/// The shape and settings of an RMS norm launch.
#[derive(Clone, Copy)]
pub(crate) struct RmsNormShape {
    /// The batch size.
    pub(crate) n: i32,
    /// The board positions.
    pub(crate) xy: i32,
    /// The channels.
    pub(crate) c: i32,
    /// The epsilon.
    pub(crate) epsilon: f32,
    /// The activation after the norm.
    pub(crate) activation: i32,
}

/// The threads and shared memory of the scalar RMS norm kernels: the power of two from the
/// channels up to `targetNumThreads`.
fn rms_norm_scalar_threads(c: i32) -> (i32, i32) {
    let mut threads = 1;
    while threads < c && threads < TARGET_NUM_THREADS {
        threads *= 2;
    }
    (threads, threads * FLOAT_BYTES)
}

/// The elements per thread and threads of the vectorized half NHWC RMS norm kernels, or `None`
/// when they cannot cover the channels (KataGo's `cSize % 2 == 0` branches).
fn rms_norm_half_vec(c: i32) -> Option<(i32, i32)> {
    if c % 2 != 0 {
        return None;
    }
    let half_pairs = c / 2;
    if half_pairs <= 512 && half_pairs % GPU_WARP_BLOCK_MULTIPLE == 0 {
        return Some((1, half_pairs));
    }
    if half_pairs % (2 * GPU_WARP_BLOCK_MULTIPLE) == 0 && half_pairs / 2 <= 512 {
        return Some((2, half_pairs / 2));
    }
    if half_pairs % (4 * GPU_WARP_BLOCK_MULTIPLE) == 0 && half_pairs / 4 <= 512 {
        return Some((4, half_pairs / 4));
    }
    None
}

/// KataGo 1.18.1 `customCudaMaskedResidualAddRMSNormNHWC`: `trunk += delta`, then the RMS
/// norm of `trunk` into `out`. `b.input` is the trunk.
pub(crate) fn masked_residual_add_rms_norm_nhwc(
    k: &Kernels,
    s: &CudaStream,
    half: bool,
    b: RmsNormBufs,
    delta: DevPtr,
    sh: RmsNormShape,
) -> Result<(), BackendError> {
    let what = "customCudaMaskedResidualAddRMSNormNHWC";
    check_buffer_index_fits_int(i64::from(sh.n), i64::from(sh.xy), i64::from(sh.c), what)?;
    let total_positions = sh.n * sh.xy;
    if total_positions <= 0 {
        return Ok(());
    }
    let args = [
        P(b.input),
        P(delta),
        P(b.out),
        P(b.gamma),
        P(b.beta),
        P(b.mask),
        I(sh.n),
        I(sh.xy),
        I(sh.c),
        F(sh.epsilon),
        I(sh.activation),
    ];
    let grid = dim3(total_positions, 1, 1);
    if half && let Some((elts, threads)) = rms_norm_half_vec(sh.c) {
        let name = format!("residualAddRmsNormGammaBetaNHWCHalfVecKernel<{elts}>");
        return launch(k, s, &name, grid, dim3(threads, 1, 1), 0, &args);
    }
    let (threads, shared) = rms_norm_scalar_threads(sh.c);
    let name = pick(
        half,
        "residualAddRmsNormGammaBetaNHWCKernel",
        "residualAddRmsNormGammaBetaNHWCHalfKernel",
    );
    launch(k, s, name, grid, dim3(threads, 1, 1), shared, &args)
}

/// The arguments of the RMS norm kernels.
fn rms_norm_args(b: RmsNormBufs, sh: RmsNormShape, size0: i32, size1: i32) -> [Arg; 10] {
    [
        P(b.input),
        P(b.out),
        P(b.gamma),
        P(b.beta),
        P(b.mask),
        I(sh.n),
        I(size0),
        I(size1),
        F(sh.epsilon),
        I(sh.activation),
    ]
}

/// KataGo 1.18.1 `customCudaRMSNormGammaBetaNHWC`.
pub(crate) fn rms_norm_gamma_beta_nhwc(
    k: &Kernels,
    s: &CudaStream,
    half: bool,
    b: RmsNormBufs,
    sh: RmsNormShape,
) -> Result<(), BackendError> {
    let what = "customCudaRMSNormGammaBetaNHWC";
    check_buffer_index_fits_int(i64::from(sh.n), i64::from(sh.xy), i64::from(sh.c), what)?;
    let total_positions = sh.n * sh.xy;
    if total_positions <= 0 {
        return Ok(());
    }
    let args = rms_norm_args(b, sh, sh.xy, sh.c);
    let grid = dim3(total_positions, 1, 1);
    if half && let Some((elts, threads)) = rms_norm_half_vec(sh.c) {
        let name = format!("rmsNormGammaBetaNHWCHalfVecKernel<{elts}>");
        return launch(k, s, &name, grid, dim3(threads, 1, 1), 0, &args);
    }
    // Fallback to the scalar kernel for shapes the vectorized path cannot cover.
    let (threads, shared) = rms_norm_scalar_threads(sh.c);
    let name = pick(
        half,
        "rmsNormGammaBetaNHWCKernel",
        "rmsNormGammaBetaNHWCHalfKernel",
    );
    launch(k, s, name, grid, dim3(threads, 1, 1), shared, &args)
}

/// KataGo 1.18.1 `customCudaRMSNormGammaBetaNCHW`.
pub(crate) fn rms_norm_gamma_beta_nchw(
    k: &Kernels,
    s: &CudaStream,
    half: bool,
    b: RmsNormBufs,
    sh: RmsNormShape,
) -> Result<(), BackendError> {
    let what = "customCudaRMSNormGammaBetaNCHW";
    check_buffer_index_fits_int(i64::from(sh.n), i64::from(sh.c), i64::from(sh.xy), what)?;
    let total_positions = sh.n * sh.xy;
    if total_positions <= 0 {
        return Ok(());
    }
    let (threads, shared) = rms_norm_scalar_threads(sh.c);
    let name = pick(
        half,
        "rmsNormGammaBetaNCHWKernel",
        "rmsNormGammaBetaNCHWHalfKernel",
    );
    let args = rms_norm_args(b, sh, sh.c, sh.xy);
    launch(
        k,
        s,
        name,
        dim3(total_positions, 1, 1),
        dim3(threads, 1, 1),
        shared,
        &args,
    )
}

/// KataGo 1.18.1 `spatialRMSNormBlocksPerBatch`.
fn spatial_rms_norm_blocks_per_batch(total_elems: i32) -> i32 {
    let max_useful = ((total_elems + TARGET_NUM_THREADS - 1) / TARGET_NUM_THREADS).max(1);
    SPATIAL_RMSNORM_BLOCKS_PER_BATCH.min(max_useful)
}

/// KataGo 1.18.1 `spatialRMSNormApplyBlocks`: grid-stride caps the blocks at 256.
fn spatial_rms_norm_apply_blocks(total_elems: i32, threads: i32) -> i32 {
    ((total_elems + threads - 1) / threads).clamp(1, 256)
}

/// KataGo 1.18.1 `customCudaSpatialRMSNormNHWC` and `customCudaSpatialRMSNormNCHW`: the RMS
/// norm over each board, in three kernels. `sum_sq_buf` holds
/// [`CUDA_SPATIAL_RMSNORM_SUMSQ_STRIDE`] floats for each batch element.
#[expect(clippy::too_many_arguments, reason = "KataGo's arguments")]
pub(crate) fn spatial_rms_norm(
    k: &Kernels,
    s: &CudaStream,
    half: bool,
    nhwc: bool,
    b: RmsNormBufs,
    mask_sum: DevPtr,
    sh: RmsNormShape,
    sum_sq_buf: DevPtr,
) -> Result<(), BackendError> {
    let layout = if nhwc { "NHWC" } else { "NCHW" };
    let what = format!("customCudaSpatialRMSNorm{layout}");
    if sh.n <= 0 {
        return Ok(());
    }
    check_grid_limit(sh.n, &format!("{what}: nSize"))?;
    check_buffer_index_fits_int(i64::from(sh.n), i64::from(sh.xy), i64::from(sh.c), &what)?;
    let total_elems = sh.xy * sh.c;
    let blocks_per_batch = spatial_rms_norm_blocks_per_batch(total_elems);
    let partial_stride = SPATIAL_RMSNORM_BLOCKS_PER_BATCH + 1;

    let threads1 = TARGET_NUM_THREADS;
    let shared1 = threads1 * FLOAT_BYTES;
    let sum_sq = format!(
        "spatialRMSNormSumSq{}Kernel<{nhwc}>",
        if half { "Half" } else { "" }
    );
    let args1 = [
        P(b.input),
        P(b.mask),
        P(sum_sq_buf),
        I(total_elems),
        I(sh.c),
        I(sh.xy),
        I(blocks_per_batch),
        I(partial_stride),
    ];
    let grid1 = dim3(blocks_per_batch, sh.n, 1);
    launch(k, s, &sum_sq, grid1, dim3(threads1, 1, 1), shared1, &args1)?;

    let args_r = [
        P(sum_sq_buf),
        P(sum_sq_buf),
        I(blocks_per_batch),
        I(partial_stride),
    ];
    let one = dim3(1, 1, 1);
    launch(
        k,
        s,
        "spatialRMSNormReduceKernel",
        dim3(sh.n, 1, 1),
        one,
        0,
        &args_r,
    )?;

    let threads2 = TARGET_NUM_THREADS;
    // The half NHWC kernel processes half2 pairs when cSize is even, the common case. For odd
    // cSize it falls back to a scalar loop and this undercounts blocks, which grid-striding
    // keeps correct.
    let apply_elems = if half && nhwc {
        total_elems / 2
    } else {
        total_elems
    };
    let apply_blocks = spatial_rms_norm_apply_blocks(apply_elems, threads2);
    let apply = format!(
        "spatialRMSNormApply{layout}{}Kernel",
        if half { "Half" } else { "" }
    );
    let args2 = [
        P(b.input),
        P(b.out),
        P(b.gamma),
        P(b.beta),
        P(b.mask),
        P(mask_sum),
        P(sum_sq_buf),
        I(total_elems),
        I(sh.c),
        I(sh.xy),
        F(sh.epsilon),
        I(sh.activation),
        I(blocks_per_batch),
        I(partial_stride),
    ];
    let grid2 = dim3(apply_blocks, sh.n, 1);
    launch(k, s, &apply, grid2, dim3(threads2, 1, 1), 0, &args2)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn split_threads_follows_katago() {
        assert_eq!(split_threads_across_dim01(1000, 7), (256, 4, 1, 7));
        assert_eq!(split_threads_across_dim01(361, 7), (361, 1, 1, 7));
        assert_eq!(split_threads_across_dim01(19, 100), (19, 1, 26, 4));
    }

    #[test]
    fn kernel_names_are_in_the_ptx() {
        let names: Vec<&str> = include_str!("kernels/katago_kernels.names.tsv")
            .lines()
            .filter_map(|l| l.split_once('\t').map(|(n, _)| n))
            .collect();
        for layout in ["NCHW", "NHWC"] {
            for act in [
                ACTIVATION_IDENTITY,
                ACTIVATION_RELU,
                ACTIVATION_MISH,
                ACTIVATION_SILU,
                ACTIVATION_MISH_SCALE8,
            ] {
                for masked in [false, true] {
                    for half in [false, true] {
                        let name = c_scale_bias_name(layout, act, masked, half).unwrap();
                        assert!(names.contains(&name.as_str()), "{name}");
                    }
                }
            }
            for half in ["", "Half"] {
                let apply = format!("spatialRMSNormApply{layout}{half}Kernel");
                assert!(names.contains(&apply.as_str()), "{apply}");
            }
        }
        for half in ["", "Half"] {
            for act in ["", "Relu", "Mish", "Silu", "MishScale8"] {
                let name = format!("addCBiasInplaceNC{half}Kernel{act}");
                assert!(names.contains(&name.as_str()), "{name}");
            }
            for nhwc in [true, false] {
                let name = format!("spatialRMSNormSumSq{half}Kernel<{nhwc}>");
                assert!(names.contains(&name.as_str()), "{name}");
            }
        }
        for (q, v) in [(32, 32), (32, 16), (64, 64), (64, 32), (32, 64)] {
            for t in ["Float", "Half"] {
                let name = format!("flashAttentionKernel{t}<{q}, {v}, 128, 32, 1>");
                assert!(names.contains(&name.as_str()), "{name}");
            }
        }
        assert!(c_scale_bias_name("NCHW", 7, false, false).is_err());
    }

    #[test]
    fn rms_norm_half_vec_picks_katago_branches() {
        assert_eq!(rms_norm_half_vec(384), Some((1, 192)));
        assert_eq!(rms_norm_half_vec(2048), Some((2, 512)));
        assert_eq!(rms_norm_half_vec(100), None);
        assert_eq!(rms_norm_half_vec(101), None);
    }

    /// Runs a few launchers on the GPU, against the same sums on the CPU. Needs an NVIDIA
    /// GPU: `cargo test --features cuda -- --ignored launchers_run_on_the_gpu`.
    #[test]
    #[ignore = "needs an NVIDIA GPU"]
    fn launchers_run_on_the_gpu() {
        use cudarc::driver::{CudaContext, DevicePtr};
        let ctx = CudaContext::new(0).unwrap();
        let s = ctx.new_stream().unwrap();
        let k = Kernels::load(&ctx).unwrap();
        let (n, c, xy) = (2, 3, 5);
        let input: Vec<f32> = (0..n * c * xy).map(|i| (i as f32 - 12.0) * 0.25).collect();
        let scale = [1.0f32, 2.0, -1.0];
        let bias = [0.5f32, -1.0, 0.0];
        let mask: Vec<f32> = (0..n * xy)
            .map(|i| if i % 4 == 3 { 0.0 } else { 1.0 })
            .collect();
        let d_in = s.clone_htod(&input).unwrap();
        let d_scale = s.clone_htod(&scale).unwrap();
        let d_bias = s.clone_htod(&bias).unwrap();
        let d_mask = s.clone_htod(&mask).unwrap();
        let d_out = s.alloc_zeros::<f32>(input.len()).unwrap();
        let p = |b: &cudarc::driver::CudaSlice<f32>| b.device_ptr(&s).0;
        let bufs = ScaleBiasBufs {
            input: p(&d_in),
            out: p(&d_out),
            scale: p(&d_scale),
            biases: p(&d_bias),
            mask: p(&d_mask),
        };
        let (ni, ci, xyi) = (n as i32, c as i32, xy as i32);
        apply_c_scale_bias_nchw(&k, &s, false, bufs, ni, ci, xyi, ACTIVATION_RELU).unwrap();
        let out = s.clone_dtoh(&d_out).unwrap();
        for b in 0..n {
            for ch in 0..c {
                for i in 0..xy {
                    let at = (b * c + ch) * xy + i;
                    let want = (input[at] * scale[ch] + bias[ch]).max(0.0) * mask[b * xy + i];
                    assert_eq!(out[at], want, "{b} {ch} {i}");
                }
            }
        }
        // Concatenation, and the half copies, which round to the nearest half.
        let d_cat = s.alloc_zeros::<f32>(input.len() * 2).unwrap();
        let chw = ci * xyi;
        channel_concat(&k, &s, false, p(&d_in), p(&d_out), p(&d_cat), chw, chw, ni).unwrap();
        let cat = s.clone_dtoh(&d_cat).unwrap();
        let chw = c * xy;
        assert_eq!(cat[chw..2 * chw], out[..chw]);
        assert_eq!(cat[2 * chw..3 * chw], input[chw..]);
        let d_half = s.alloc_zeros::<u16>(input.len()).unwrap();
        let len = input.len() as i32;
        copy_to_half(&k, &s, p(&d_in), d_half.device_ptr(&s).0, len).unwrap();
        copy_from_half(&k, &s, d_half.device_ptr(&s).0, p(&d_out), len).unwrap();
        assert_eq!(s.clone_dtoh(&d_out).unwrap(), input);
        let (major, _) = ctx.compute_capability().unwrap();
        assert_eq!(flash_attention_mma_supported(&k, &s), major >= 8);
    }

    #[test]
    fn mma_shape_follows_katago() {
        assert!(flash_attention_mma_supports_shape(8, 8, 32, 32));
        assert!(flash_attention_mma_supports_shape(8, 2, 64, 64));
        assert!(!flash_attention_mma_supports_shape(8, 3, 64, 64));
        assert!(!flash_attention_mma_supports_shape(8, 8, 32, 16));
    }
}
