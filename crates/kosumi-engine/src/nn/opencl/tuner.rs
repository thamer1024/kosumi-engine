//! KataGo 1.19.0 `cpp/neuralnet/opencltuner.cpp`, the tuning: each kernel's settings are
//! timed on the device with random inputs, and the fastest whose results agree with a
//! reference (computed on the CPU where KataGo does) is kept. The transformer layers' tuning
//! is not ported, as those layers are not (DIFFERENCES.md).

use std::io::Write;
use std::ptr;
use std::sync::atomic::{AtomicBool, Ordering};
use std::sync::mpsc;

use half::f16;

use super::Enabled;
use super::ModelInfoForTuning;
use super::ffi::{
    CL_BUILD_PROGRAM_FAILURE, CL_PROFILING_COMMAND_END, CL_PROFILING_COMMAND_START, ClCommandQueue,
    ClContext, ClDeviceId, ClEvent, ClInt, ClUlong, cl,
};
use super::helpers::{
    DeviceInfo, DevicesContext, Kernel, Mem, Program, WinogradShape, blocking_read_buffer,
    blocking_read_buffer_maybe_half, compute_spatial_rms_norm_sizing, create_read_only_buffer,
    create_read_only_buffer_half, create_read_write_buffer, create_read_write_buffer_half,
    do_add_point_wise, do_batched_hgemm_wmma_km_kn_nm, do_batched_xgemm_km_kn_nm,
    do_hgemm_wmma_nchw_icoc, do_spatial_rms_norm_apply, do_spatial_rms_norm_reduce,
    do_spatial_rms_norm_sum_sq, do_strided_batched_xgemm_direct_km_kn_nm, do_swiglu,
    do_winograd_transform, do_winograd_untransform, enqueue, get_error_message, perform_gpool_mask,
    round_up_to_multiple, round_up_to_multiple_int, set_args, try_compile_program,
};
use super::kernels::{self as k, FP16_COMPUTE_DEFINE, FP16_STORAGE_DEFINE};
use super::tune_params::{HGemmWmmaNchwParams, OpenCLTuneParams, XGemmParams};
use crate::core::rand::Rand;
use crate::nn::backend::{BackendError, LogSink};

/// KataGo `OpenCLTuner::DEFAULT_BATCH_SIZE`.
pub(crate) const DEFAULT_BATCH_SIZE: i32 = 4;
/// KataGo `OpenCLTuner::DEFAULT_WINOGRAD_3X3_TILE_SIZE`.
pub(crate) const DEFAULT_WINOGRAD_3X3_TILE_SIZE: i32 = 4;

type Params = OpenCLTuneParams;

/// Writes a line to the tuner's output, ignoring failures to write, as KataGo's `ostream`.
macro_rules! outln {
    ($out:expr, $($arg:tt)*) => {{
        let _ = writeln!($out, $($arg)*);
    }};
}

/// A double as C++'s `ostream` writes it by default (`%g` with 6 significant digits).
fn fmt_g(x: f64) -> String {
    if x.is_nan() {
        return "nan".to_owned();
    }
    if x.is_infinite() {
        return if x > 0.0 { "inf" } else { "-inf" }.to_owned();
    }
    if x == 0.0 {
        return "0".to_owned();
    }
    let sci = format!("{x:.5e}");
    let (mantissa, exp) = sci.split_once('e').expect("{:e} has an exponent");
    let exp: i32 = exp.parse().expect("{:e} has an integer exponent");
    let trim = |s: &str| -> String {
        if s.contains('.') {
            s.trim_end_matches('0').trim_end_matches('.').to_owned()
        } else {
            s.to_owned()
        }
    };
    if !(-4..6).contains(&exp) {
        let sign = if exp < 0 { '-' } else { '+' };
        format!("{}e{sign}{:02}", trim(mantissa), exp.abs())
    } else {
        let decimals = (5 - exp).max(0) as usize;
        trim(&format!("{x:.decimals$}"))
    }
}

/// KataGo `half_float::half_cast<half_t>(double)`: the nearest half, ties to even, rounded
/// once. `f16::from_f64` goes through `f32` where the CPU has F16C, and so rounds twice.
fn half_cast(d: f64) -> f16 {
    let h = f16::from_f64(d);
    if !h.is_finite() || d.is_nan() {
        return h;
    }
    // Double rounding is off by at most one half ulp; pick the nearest of h and its neighbours.
    let bits = h.to_bits();
    let mut best = h;
    for nb in [bits.wrapping_sub(1), bits.wrapping_add(1)] {
        let c = f16::from_bits(nb);
        // Stay on the same side of zero and within the finite halves.
        if !c.is_finite() || (nb & 0x7fff) == 0x7fff || (nb ^ bits) & 0x8000 != 0 {
            continue;
        }
        let (dc, db) = ((c.to_f64() - d).abs(), (best.to_f64() - d).abs());
        if dc < db || (dc == db && nb & 1 == 0) {
            best = c;
        }
    }
    best
}

/// KataGo `roundUpToMultipleInt` on ints.
fn round_up(size: i32, of_this: i32) -> i32 {
    round_up_to_multiple_int(size as usize, of_this as usize)
}

// ---------------------------------------------------------------------------------------------
// Buffers of random and constant values

/// KataGo `constantReadOnlyBufferFloat`.
fn constant_read_only_buffer_float(
    context: ClContext,
    num_elts: i32,
    constant: f32,
) -> Result<Mem, BackendError> {
    create_read_only_buffer(context, &mut vec![constant; num_elts as usize])
}

/// KataGo `constantReadOnlyBufferHalf`.
fn constant_read_only_buffer_half(
    context: ClContext,
    num_elts: i32,
    constant: f32,
) -> Result<Mem, BackendError> {
    create_read_only_buffer_half(
        context,
        &mut vec![f16::from_f32(constant); num_elts as usize],
    )
}

/// KataGo `randomReadOnlyBufferFloat`: the buffer and its values.
fn random_read_only_buffer_float(
    seed: &str,
    context: ClContext,
    num_elts: i32,
    scale: f64,
) -> Result<(Mem, Vec<f32>), BackendError> {
    let mut rand = Rand::from_seed(seed);
    let mut buf: Vec<f32> = (0..num_elts)
        .map(|_| (rand.next_f64() * scale) as f32)
        .collect();
    let ret = buf.clone();
    Ok((create_read_only_buffer(context, &mut buf)?, ret))
}

/// KataGo `randomReadOnlyBufferHalf`: the buffer and its values before rounding to halves.
fn random_read_only_buffer_half(
    seed: &str,
    context: ClContext,
    num_elts: i32,
    scale: f64,
) -> Result<(Mem, Vec<f32>), BackendError> {
    let mut rand = Rand::from_seed(seed);
    let mut ret = Vec::with_capacity(num_elts as usize);
    let mut buf = Vec::with_capacity(num_elts as usize);
    for _ in 0..num_elts {
        let d = rand.next_f64() * scale;
        ret.push(d as f32);
        buf.push(half_cast(d));
    }
    Ok((create_read_only_buffer_half(context, &mut buf)?, ret))
}

/// The shape of KataGo's `randomReadOnly3dPaddedBuffer*`: random values in the first `y_size`
/// rows and `x_size` columns of each of `batch_size` matrices, zeros in the padding.
#[derive(Debug, Clone, Copy)]
struct Padded3d {
    batch_size: i32,
    y_size: i32,
    y_size_padded: i32,
    x_size: i32,
    x_size_padded: i32,
}

/// The values of KataGo's `randomReadOnly3dPaddedBuffer*`, before rounding.
fn padded_3d_values(seed: &str, s: Padded3d, scale: f64) -> Vec<f64> {
    let mut rand = Rand::from_seed(seed);
    let len = (s.batch_size * s.y_size_padded * s.x_size_padded) as usize;
    let mut values = Vec::with_capacity(len);
    for _ in 0..s.batch_size {
        for y in 0..s.y_size_padded {
            for x in 0..s.x_size_padded {
                values.push(if y < s.y_size && x < s.x_size {
                    rand.next_f64() * scale
                } else {
                    0.0
                });
            }
        }
    }
    values
}

/// KataGo `randomReadOnly3dPaddedBufferFloat` and `randomReadOnly3dPaddedBufferHalf`: the
/// buffer, of halves when `half`, and its values before rounding.
fn random_read_only_3d_padded_buffer(
    half: bool,
    seed: &str,
    context: ClContext,
    s: Padded3d,
    scale: f64,
) -> Result<(Mem, Vec<f32>), BackendError> {
    let values = padded_3d_values(seed, s, scale);
    let ret: Vec<f32> = values.iter().map(|&d| d as f32).collect();
    let mem = if half {
        let mut buf: Vec<f16> = values.iter().map(|&d| half_cast(d)).collect();
        create_read_only_buffer_half(context, &mut buf)?
    } else {
        let mut buf = ret.clone();
        create_read_only_buffer(context, &mut buf)?
    };
    Ok((mem, ret))
}

/// KataGo `createReadWriteBufferFloatZeros`.
fn create_read_write_buffer_float_zeros(
    context: ClContext,
    num_elts: i32,
) -> Result<Mem, BackendError> {
    create_read_write_buffer(context, &mut vec![0.0; num_elts as usize])
}

/// KataGo `createReadWriteBufferHalfZeros`.
fn create_read_write_buffer_half_zeros(
    context: ClContext,
    num_elts: i32,
) -> Result<Mem, BackendError> {
    create_read_write_buffer_half(context, &mut vec![f16::ZERO; num_elts as usize])
}

/// `createReadWriteBufferFloatZeros` or `createReadWriteBufferHalfZeros`.
fn create_zeros(context: ClContext, num_elts: i32, half: bool) -> Result<Mem, BackendError> {
    if half {
        create_read_write_buffer_half_zeros(context, num_elts)
    } else {
        create_read_write_buffer_float_zeros(context, num_elts)
    }
}

/// KataGo `randomReadOnlyBufferHalf` or `randomReadOnlyBufferFloat`.
fn random_buffer(
    half: bool,
    seed: &str,
    context: ClContext,
    num_elts: i32,
    scale: f64,
) -> Result<(Mem, Vec<f32>), BackendError> {
    if half {
        random_read_only_buffer_half(seed, context, num_elts, scale)
    } else {
        random_read_only_buffer_float(seed, context, num_elts, scale)
    }
}

/// `n` values of `Rand(seed).nextDouble(1.0)`, as KataGo fills its CPU references' inputs.
fn random_floats(seed: &str, n: i32) -> Vec<f32> {
    let mut rand = Rand::from_seed(seed);
    (0..n).map(|_| rand.next_f64() as f32).collect()
}

/// The read-write buffer KataGo's `makeAccumBuf` makes: `Rand(seed)` values, of halves when
/// `half`.
fn random_read_write_buffer(
    half: bool,
    seed: &str,
    context: ClContext,
    num_elts: i32,
) -> Result<Mem, BackendError> {
    let mut rand = Rand::from_seed(seed);
    if half {
        let mut buf: Vec<f16> = (0..num_elts).map(|_| half_cast(rand.next_f64())).collect();
        create_read_write_buffer_half(context, &mut buf)
    } else {
        let mut buf: Vec<f32> = (0..num_elts).map(|_| rand.next_f64() as f32).collect();
        create_read_write_buffer(context, &mut buf)
    }
}

// ---------------------------------------------------------------------------------------------
// The lists of configurations

/// KataGo `addConfigs`: each config with each value, values outermost.
fn add_configs(configs: &mut Vec<Params>, apply: impl Fn(&mut Params, i32), values: &[i32]) {
    let mut new_cfgs = Vec::with_capacity(values.len() * configs.len());
    for &value in values {
        for cfg in configs.iter() {
            let mut cfg = *cfg;
            apply(&mut cfg, value);
            new_cfgs.push(cfg);
        }
    }
    *configs = new_cfgs;
}

/// KataGo `filterConfigs`.
fn filter_configs(configs: &mut Vec<Params>, is_valid: impl Fn(&Params) -> bool) {
    configs.retain(is_valid);
}

/// KataGo `shuffleConfigs`, with a random seed as KataGo's `Rand rand;`.
fn shuffle_configs(configs: &mut [Params]) {
    let mut rand = Rand::from_u64_seed(crate::engine::entropy_seed());
    if configs.is_empty() {
        return;
    }
    for i in (1..configs.len()).rev() {
        let j = rand.next_u64_below(i as u64 + 1) as usize;
        configs.swap(i, j);
    }
}

/// KataGo `dedupConfigsStable`.
fn dedup_configs_stable(configs: &mut Vec<Params>) {
    let mut deduped: Vec<Params> = Vec::with_capacity(configs.len());
    for cfg in configs.iter() {
        if !deduped.contains(cfg) {
            deduped.push(*cfg);
        }
    }
    *configs = deduped;
}

// ---------------------------------------------------------------------------------------------
// Timing and comparing the configurations

/// KataGo `OpenCLTuneAccums`.
#[derive(Debug, Default)]
struct TuneAccums {
    bad: bool,
    bad_err: ClInt,
    detailed_error_message: String,
    weight_counted: f64,
    weighted_time_taken: f64,
}

impl TuneAccums {
    fn failed(err: ClInt, detailed_error_message: String) -> Self {
        Self {
            bad: true,
            bad_err: err,
            detailed_error_message,
            ..Self::default()
        }
    }

    fn fail(&mut self, err: ClInt) {
        if !self.bad {
            self.bad = true;
            self.bad_err = err;
        }
    }

    /// KataGo `countResultAndFreeEvent`.
    fn count_result_and_free_event(
        &mut self,
        err: ClInt,
        event: ClEvent,
        weight: f64,
    ) -> Result<(), BackendError> {
        if err != 0 {
            self.fail(err);
            return Ok(());
        }
        let api = cl();
        // SAFETY: the event was returned by the enqueue that succeeded.
        let err = unsafe { (api.clWaitForEvents)(1, &raw const event) };
        // If the kernel does bad things the error might also pop up here
        if err != 0 {
            self.fail(err);
            return Ok(());
        }
        let mut time_start: ClUlong = 0;
        let mut time_end: ClUlong = 0;
        for (param, value) in [
            (CL_PROFILING_COMMAND_START, &mut time_start),
            (CL_PROFILING_COMMAND_END, &mut time_end),
        ] {
            // SAFETY: the value has the size given, and the queue has profiling enabled.
            let err = unsafe {
                (api.clGetEventProfilingInfo)(
                    event,
                    param,
                    size_of::<ClUlong>(),
                    ptr::from_mut(value).cast(),
                    ptr::null_mut(),
                )
            };
            super::helpers::check_err(err, "clGetEventProfilingInfo")?;
        }
        self.weighted_time_taken += time_end.wrapping_sub(time_start) as f64 * 1e-9 * weight;
        self.weight_counted += weight;
        // SAFETY: the event is released once.
        unsafe { (api.clReleaseEvent)(event) };
        Ok(())
    }
}

/// One test of a configuration: whether to compute on the CPU, and the accumulated timings
/// with the results. Errors are KataGo's exceptions.
type TestFn<'a> = dyn FnMut(&Params, bool) -> Result<(TuneAccums, Vec<f32>), BackendError> + 'a;

/// What the tuner prints, KataGo's `verboseErrors` and `verboseTuner`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct Verbosity {
    pub errors: bool,
    pub tuner: bool,
}

/// How [`test_all_configs`] compares and stops, KataGo's `stopOnReferenceImplFail` and
/// `errorToleranceScale`.
#[derive(Debug, Clone, Copy)]
struct Judging {
    stop_on_reference_impl_fail: bool,
    error_tolerance_scale: f64,
}

/// KataGo `testAllConfigs`: the calls per second of the best configuration, which becomes
/// `current_config`, or `None` when none worked (or the reference failed and `judging` says
/// to stop).
#[expect(clippy::too_many_arguments, reason = "as KataGo's function")]
fn test_all_configs(
    judging: Judging,
    configs_to_test: &[Params],
    current_config: &mut Params,
    reference_config: Params,
    out: &mut dyn Write,
    verbose: Verbosity,
    get_desc: fn(&Params) -> String,
    test_config: &mut TestFn,
) -> Result<Option<f64>, BackendError> {
    let mut configs = configs_to_test.to_vec();
    // Insert the reference configuration first
    configs.insert(0, reference_config);
    dedup_configs_stable(&mut configs);

    let mut best_score = 0.0;
    let mut best_kernels_per_second = 0.0;
    let mut last_best_idx = 0;
    let mut anything_good_yet = false;

    // First get a result computed on CPU to compare to.
    let (cpu_accums, mut reference_ret) = test_config(&reference_config, true)?;
    let mut reference_ret_is_filled = !cpu_accums.bad;

    outln!(out, "Testing {} different configs", configs.len());
    for (i, cfg) in configs.iter().enumerate() {
        let (accums, ret) = test_config(cfg, false)?;
        if accums.bad {
            if verbose.errors {
                outln!(
                    out,
                    "Tuning {i}/{} failed: {}",
                    configs.len(),
                    get_error_message(accums.bad_err)
                );
                if !accums.detailed_error_message.is_empty() {
                    outln!(out, "{}", accums.detailed_error_message);
                }
            }
            if i == 0 {
                if judging.stop_on_reference_impl_fail {
                    return Ok(None);
                }
                outln!(
                    out,
                    "WARNING: Reference implementation failed: {}",
                    get_error_message(accums.bad_err)
                );
            }
        } else {
            if !reference_ret_is_filled {
                // There was no CPU result, so just use the first GPU result to compare error
                // against. Unless something has gone really weird, this should be the
                // reference GPU implementation
                reference_ret.clone_from(&ret);
                reference_ret_is_filled = true;
            }
            let kernels_per_second = accums.weight_counted / accums.weighted_time_taken;
            let error_prop = error_prop(&reference_ret, &ret, judging.error_tolerance_scale);
            let score = kernels_per_second
                * error_penalty_factor(error_prop, judging.error_tolerance_scale);
            if verbose.tuner || score > best_score || !anything_good_yet {
                let mark = match (verbose.tuner, score > best_score) {
                    (false, _) => "",
                    (true, true) => "* ",
                    (true, false) => "  ",
                };
                outln!(
                    out,
                    "Tuning {mark}{i}/{}{} Calls/sec {} ErrorProp {} {}",
                    configs.len(),
                    if i == 0 { " (reference)" } else { "" },
                    fmt_g(kernels_per_second),
                    fmt_g(error_prop),
                    get_desc(cfg)
                );
            }
            if score > best_score {
                anything_good_yet = true;
                best_kernels_per_second = kernels_per_second;
                best_score = score;
                *current_config = *cfg;
                last_best_idx = i;
            }
        }
        if i % 20 == 0 && i >= last_best_idx + 10 {
            outln!(out, "Tuning {i}/{} ...", configs.len());
        }
    }
    if !anything_good_yet {
        outln!(out, "ERROR: Could not find any configuration that worked");
        return Ok(None);
    }
    Ok(Some(best_kernels_per_second))
}

/// The relative error of `ret` from `reference_ret` in `testAllConfigs`, 1 when too large.
fn error_prop(reference_ret: &[f32], ret: &[f32], error_tolerance_scale: f64) -> f64 {
    let mut squerr = 0.0;
    let mut sqmag = 0.0;
    if reference_ret.len() == ret.len() {
        for (&r, &x) in reference_ret.iter().zip(ret) {
            if !r.is_finite() || !x.is_finite() {
                squerr = f64::INFINITY;
            } else {
                let diff = f64::from(r) - f64::from(x);
                squerr += diff * diff;
                sqmag += f64::from(r) * f64::from(r);
            }
        }
    } else {
        squerr = f64::INFINITY;
    }
    let error_prop = (squerr / (sqmag + 1e-30)).sqrt();
    let threshold = error_prop_break_threshold(error_tolerance_scale);
    if !error_prop.is_finite() || error_prop > threshold {
        1.0
    } else {
        error_prop
    }
}

fn error_prop_break_threshold(error_tolerance_scale: f64) -> f64 {
    0.5f64.min(error_tolerance_scale * 5.0)
}

/// The factor `testAllConfigs` scales the calls per second by for the error.
fn error_penalty_factor(error_prop: f64, error_tolerance_scale: f64) -> f64 {
    let mut factor = 1.0 - (error_prop / (error_prop + error_tolerance_scale)).sqrt();
    if error_prop > 1e-5 {
        factor *= 0.90;
    }
    if error_prop > error_prop_break_threshold(error_tolerance_scale) {
        factor = 0.0;
    }
    factor
}

// ---------------------------------------------------------------------------------------------
// What every tuning shares

/// The device and the sizes being tuned for, the arguments every KataGo `tune*` takes.
struct Env<'a> {
    context: ClContext,
    queue: ClCommandQueue,
    devices: &'a [ClDeviceId],
    batch_size: i32,
    nn_x_len: i32,
    nn_y_len: i32,
    model_info: &'a ModelInfoForTuning,
    full: bool,
    verbose: Verbosity,
}

/// KataGo's `tryCompileProgram` and `clCreateKernel` at the start of each test: a failure is
/// the inner error, the test's bad result.
fn compile_kernel(
    env: &Env,
    name: &str,
    source: &str,
    options: &str,
    kernel_name: &str,
) -> Result<Result<(Program, Kernel), TuneAccums>, BackendError> {
    let program = match try_compile_program(name, env.context, env.devices, source, options)? {
        Ok(program) => program,
        Err(message) => return Ok(Err(TuneAccums::failed(CL_BUILD_PROGRAM_FAILURE, message))),
    };
    match Kernel::try_new(&program, kernel_name) {
        Ok(kernel) => Ok(Ok((program, kernel))),
        Err(err) => Ok(Err(TuneAccums::failed(err, String::new()))),
    }
}

/// The compiled kernel, or the test's bad result.
macro_rules! kernel_or_bad {
    ($e:expr) => {
        match $e? {
            Ok(program_and_kernel) => program_and_kernel,
            Err(accums) => return Ok((accums, Vec::new())),
        }
    };
}

/// KataGo `cpuBatchedMatMul`.
#[expect(clippy::too_many_arguments, reason = "as KataGo's function")]
fn cpu_batched_mat_mul(
    input_vec: &[f32],
    filter_vec: &[f32],
    out_base: &mut [f32],
    batch_size: i32,
    m_size: i32,
    n_size: i32,
    k_size: i32,
    input_stride: i32,
    filter_stride: i32,
    output_stride: i32,
) {
    let (m_size, n_size, k_size) = (m_size as usize, n_size as usize, k_size as usize);
    let (input_stride, filter_stride, output_stride) = (
        input_stride as usize,
        filter_stride as usize,
        output_stride as usize,
    );
    for b in 0..batch_size as usize {
        for m2 in (0..m_size).step_by(16) {
            for n2 in (0..n_size).step_by(16) {
                // Zero out target
                for m in m2..(m2 + 16).min(m_size) {
                    for n in n2..(n2 + 16).min(n_size) {
                        out_base[b * output_stride + (m + n * m_size)] = 0.0;
                    }
                }
                for k in 0..k_size {
                    for m in m2..(m2 + 16).min(m_size) {
                        for n in n2..(n2 + 16).min(n_size) {
                            out_base[b * output_stride + (m + n * m_size)] += input_vec
                                [b * input_stride + (m + k * m_size)]
                                * filter_vec[b * filter_stride + (n + k * n_size)];
                        }
                    }
                }
            }
        }
    }
}

/// KataGo `GemmTuneCase`: one test case for matmul tuning, a (inChannels, outChannels) pair
/// with a weight.
#[derive(Debug, Clone, Copy)]
struct GemmTuneCase {
    in_channels: i32,
    out_channels: i32,
    weight: f64,
}

/// KataGo `getGemmTuneCases`: the test cases for matmul tuning based on model info, with
/// the transformer's projections when `include_transformer_cases` and the model has them.
fn get_gemm_tune_cases(
    model_info: &ModelInfoForTuning,
    include_transformer_cases: bool,
    use_3x3: bool,
) -> Vec<GemmTuneCase> {
    let mi = model_info;
    // Compute max conv channels for a "worst case" square matmul test case
    let max_conv_channels = if use_3x3 {
        mi.max_conv_channels_3x3
    } else {
        mi.max_conv_channels_1x1
    }
    .max(mi.trunk_num_channels)
    .max(mi.mid_num_channels)
    .max(mi.regular_num_channels)
    .max(mi.gpool_num_channels);

    let case = |in_channels, out_channels, weight| GemmTuneCase {
        in_channels,
        out_channels,
        weight,
    };
    let mut cases = vec![
        // Warmup case (weight 0)
        case(mi.trunk_num_channels, mi.mid_num_channels, 0.0),
        // Standard conv cases
        case(mi.trunk_num_channels, mi.mid_num_channels, 1.0),
        case(mi.mid_num_channels, mi.trunk_num_channels, 1.0),
        case(mi.trunk_num_channels, mi.regular_num_channels, 0.2),
        case(mi.trunk_num_channels, mi.gpool_num_channels, 0.2),
        case(max_conv_channels, max_conv_channels, 1.0),
    ];
    // Transformer projection cases
    if include_transformer_cases && mi.transformer_num_heads > 0 {
        let transformer_qkc = mi.transformer_num_heads * mi.transformer_head_dim;
        let transformer_vc = mi.transformer_num_kv_heads * mi.transformer_v_head_dim;
        let transformer_ffnc = mi.transformer_ffn_channels;
        cases.push(case(mi.mid_num_channels, transformer_qkc, 1.0));
        cases.push(case(transformer_vc, mi.mid_num_channels, 1.0));
        cases.push(case(mi.mid_num_channels, transformer_ffnc, 1.0));
        cases.push(case(transformer_ffnc, mi.mid_num_channels, 1.0));
    }
    cases
}

/// KataGo `getMaxChannelsFromTuneCases`.
fn get_max_channels_from_tune_cases(tune_cases: &[GemmTuneCase]) -> i32 {
    tune_cases
        .iter()
        .map(|tc| tc.in_channels.max(tc.out_channels))
        .max()
        .unwrap_or(0)
        .max(0)
}

/// The largest of the model's channel counts, as KataGo's Winograd and untransform tunings
/// compute `maxChannels`.
fn max_channels_3x3(mi: &ModelInfoForTuning) -> i32 {
    mi.max_conv_channels_3x3
        .max(mi.trunk_num_channels)
        .max(mi.mid_num_channels)
        .max(mi.regular_num_channels)
        .max(mi.gpool_num_channels)
}

/// KataGo `cpuGPool`: global pooling with an all-ones mask. Input `[batchSize, numChannels,
/// xySize]`, output `[batchSize, 3, numChannels]`: mean, mean*(sqrt(maskSum)-14)*0.1, max.
fn cpu_gpool(
    input_vec: &[f32],
    out_base: &mut [f32],
    batch_size: i32,
    num_channels: i32,
    xy_size: i32,
    mask_sum: f32,
) {
    let (num_channels, xy_size) = (num_channels as usize, xy_size as usize);
    let sqrt_mask_sum = mask_sum.sqrt();
    for n in 0..batch_size as usize {
        for c in 0..num_channels {
            let mut sum = 0.0f32;
            let mut max_val = -1.0f32;
            for xy in 0..xy_size {
                let v = input_vec[(n * num_channels + c) * xy_size + xy];
                sum += v;
                // mask is 1.0 everywhere, so v + (1.0 - 1.0) = v
                max_val = max_val.max(v);
            }
            let mean = sum / mask_sum;
            let out_idx = n * num_channels * 3 + c;
            out_base[out_idx] = mean;
            out_base[out_idx + num_channels] = mean * (sqrt_mask_sum - 14.0) * 0.1;
            out_base[out_idx + num_channels * 2] = max_val;
        }
    }
}

/// Appends `padded[x + x_padded * (y + y_padded * n)]` for `n < outer`, `y < rows`,
/// `x < cols`: KataGo's compacting out of the padding.
fn compact_into(
    ret: &mut Vec<f32>,
    padded: &[f32],
    outer: i32,
    (rows, rows_padded): (i32, i32),
    (cols, cols_padded): (i32, i32),
) {
    for n in 0..outer {
        for y in 0..rows {
            for x in 0..cols {
                ret.push(padded[(x + cols_padded * (y + rows_padded * n)) as usize]);
            }
        }
    }
}

/// Reads `num_elts` values from the device and appends them, KataGo's `blockingReadBuffer`
/// (with `useFP16` for halves) into `retBase`.
fn read_append(
    queue: ClCommandQueue,
    src: &Mem,
    num_elts: i32,
    half: bool,
    ret: &mut Vec<f32>,
) -> Result<(), BackendError> {
    let start = ret.len();
    ret.resize(start + num_elts as usize, 0.0);
    blocking_read_buffer_maybe_half(queue, src.0, &mut ret[start..], half)
}

/// The weight of each of the 20 repetitions of the tunings that run one kernel ten times
/// over: 0 for the first, to warm up.
fn warmup_weight(i: i32, num_to_record: i32) -> f64 {
    if i % num_to_record == 0 { 0.0 } else { 1.0 }
}

// ---------------------------------------------------------------------------------------------
// xGemmDirect

/// KataGo `tuneXGemmDirect`: the tuned config and the best calls per second.
fn tune_xgemm_direct(
    mut current_config: Params,
    untuned_config: &Params,
    env: &Env,
    out: &mut dyn Write,
) -> Result<(Params, f64), BackendError> {
    outln!(
        out,
        "------------------------------------------------------"
    );
    outln!(
        out,
        "Tuning xGemmDirect for 1x1 convolutions and matrix mult"
    );

    let mut configs = vec![current_config];
    if env.full {
        add_configs(
            &mut configs,
            |p, v| p.x_gemm_direct.WGD = v,
            &[8, 16, 32, 64],
        );
        add_configs(
            &mut configs,
            |p, v| p.x_gemm_direct.MDIMCD = v,
            &[8, 16, 32],
        );
        add_configs(
            &mut configs,
            |p, v| p.x_gemm_direct.NDIMCD = v,
            &[8, 16, 32],
        );
        add_configs(
            &mut configs,
            |p, v| p.x_gemm_direct.MDIMAD = v,
            &[8, 16, 32],
        );
        add_configs(
            &mut configs,
            |p, v| p.x_gemm_direct.NDIMBD = v,
            &[8, 16, 32],
        );
        add_configs(&mut configs, |p, v| p.x_gemm_direct.KWID = v, &[2, 8, 16]);
        add_configs(&mut configs, |p, v| p.x_gemm_direct.VWMD = v, &[1, 2, 4, 8]);
        add_configs(&mut configs, |p, v| p.x_gemm_direct.VWND = v, &[1, 2, 4, 8]);
    } else {
        add_configs(&mut configs, |p, v| p.x_gemm_direct.WGD = v, &[8, 16, 32]);
        add_configs(
            &mut configs,
            |p, v| p.x_gemm_direct.MDIMCD = v,
            &[8, 16, 32],
        );
        add_configs(
            &mut configs,
            |p, v| p.x_gemm_direct.NDIMCD = v,
            &[8, 16, 32],
        );
        add_configs(
            &mut configs,
            |p, v| p.x_gemm_direct.MDIMAD = v,
            &[8, 16, 32],
        );
        add_configs(
            &mut configs,
            |p, v| p.x_gemm_direct.NDIMBD = v,
            &[8, 16, 32],
        );
        add_configs(&mut configs, |p, v| p.x_gemm_direct.KWID = v, &[2, 8]);
        add_configs(&mut configs, |p, v| p.x_gemm_direct.VWMD = v, &[2, 4]);
        add_configs(&mut configs, |p, v| p.x_gemm_direct.VWND = v, &[2, 4]);
    }
    add_configs(&mut configs, |p, v| p.x_gemm_direct.PADA = v, &[1]);
    add_configs(&mut configs, |p, v| p.x_gemm_direct.PADB = v, &[1]);

    filter_configs(&mut configs, |p| p.x_gemm_direct.is_valid());
    shuffle_configs(&mut configs);

    let mut reference_config = current_config;
    reference_config.x_gemm_direct = untuned_config.x_gemm_direct;
    let mut slightly_tuned_config = reference_config;
    slightly_tuned_config.x_gemm_direct.MDIMCD = 8;
    slightly_tuned_config.x_gemm_direct.NDIMCD = 8;
    slightly_tuned_config.x_gemm_direct.MDIMAD = 8;
    slightly_tuned_config.x_gemm_direct.NDIMBD = 8;
    let mut slightly_tuned_config2 = slightly_tuned_config;
    slightly_tuned_config2.x_gemm_direct.WGD = 16;

    configs.insert(0, slightly_tuned_config2);
    configs.insert(0, slightly_tuned_config);
    configs.insert(0, current_config);

    let mut test = |cfg: &Params, compute_on_cpu: bool| test_xgemm_direct(env, cfg, compute_on_cpu);
    let judging = Judging {
        stop_on_reference_impl_fail: false,
        error_tolerance_scale: 0.01,
    };
    let best = test_all_configs(
        judging,
        &configs,
        &mut current_config,
        reference_config,
        out,
        env.verbose,
        |cfg| cfg.x_gemm_direct.desc(),
        &mut test,
    )?;
    Ok((current_config, best.unwrap_or(0.0)))
}

/// The test of `tuneXGemmDirect`.
fn test_xgemm_direct(
    env: &Env,
    cfg: &Params,
    compute_on_cpu: bool,
) -> Result<(TuneAccums, Vec<f32>), BackendError> {
    let mut accums = TuneAccums::default();
    let (_program, kernel) = kernel_or_bad!(compile_kernel(
        env,
        "xgemmDirectProgram",
        k::XGEMM_DIRECT,
        &(cfg.x_gemm_direct.compile_options() + " -DROUTINE_GEMMSTRIDEDBATCHED"),
        "XgemmDirectStridedBatchedNN",
    ));

    // xGemmDirect is used for transformer projections
    let tune_cases = get_gemm_tune_cases(env.model_info, true, false);
    let max_channels = get_max_channels_from_tune_cases(&tune_cases);

    // xGemmDirect is tuned before tensor core usage is determined, and most spatial uses of
    // this kernel are superseded if tensor cores are enabled for 1x1. Use unpadded size.
    let padded_nn_xy_len = env.nn_x_len * env.nn_y_len;
    let input_num_floats_upper_bound = env.batch_size * padded_nn_xy_len * max_channels;
    let output_num_floats_upper_bound = env.batch_size * padded_nn_xy_len * max_channels;
    let filter_num_floats_upper_bound = max_channels * max_channels;
    // Input and filter are unstructured (i.e. shapeless), they're simply filled with as much
    // data as the largest rep could need and different reps may slice them differently.
    let (input, input_vec) = random_read_only_buffer_float(
        "tuneXGemmDirectInput",
        env.context,
        input_num_floats_upper_bound,
        1.0,
    )?;
    let (filter, filter_vec) = random_read_only_buffer_float(
        "tuneXGemmDirectFilter",
        env.context,
        filter_num_floats_upper_bound,
        1.0 / f64::from(max_channels).sqrt(),
    )?;
    let output = create_read_write_buffer_float_zeros(env.context, output_num_floats_upper_bound)?;
    let num_to_record = tune_cases.len();
    let reps = num_to_record * 3;
    let mut ret = Vec::new();
    for i in 0..reps {
        let tc = tune_cases[i % num_to_record];
        // Input [batchSize, inChannels, paddedNNXYLen], filter [inChannels, outChannels],
        // output [batchSize, outChannels, paddedNNXYLen].
        let filter_stride = 0; // Reuse same filter for all matrices in batch
        let input_stride = padded_nn_xy_len * tc.in_channels;
        let output_stride = padded_nn_xy_len * tc.out_channels;
        let num_out = env.batch_size * tc.out_channels * padded_nn_xy_len;

        if compute_on_cpu {
            if i >= num_to_record {
                continue;
            }
            let start = ret.len();
            ret.resize(start + num_out as usize, 0.0);
            cpu_batched_mat_mul(
                &input_vec,
                &filter_vec,
                &mut ret[start..],
                env.batch_size,
                padded_nn_xy_len,
                tc.out_channels,
                tc.in_channels,
                input_stride,
                filter_stride,
                output_stride,
            );
            continue;
        }

        let mut event = ptr::null_mut();
        let err = do_strided_batched_xgemm_direct_km_kn_nm(
            kernel.0,
            env.queue,
            cfg,
            padded_nn_xy_len,
            tc.out_channels,
            tc.in_channels,
            input_stride,
            filter_stride,
            output_stride,
            input.0,
            filter.0,
            output.0,
            env.batch_size,
            Some(&mut event),
        );
        accums.count_result_and_free_event(err, event, tc.weight)?;
        if accums.bad {
            break; // if things are bad doesn't matter if ret is shorter.
        }
        if i < num_to_record {
            read_append(env.queue, &output, num_out, false, &mut ret)?;
        }
    }
    Ok((accums, ret))
}

// ---------------------------------------------------------------------------------------------
// The Winograd matrix multiplies: xGemm, xGemm16 and hGemmWmma

/// Which of KataGo's batched matrix multiplies for the 3x3 convolutions is tuned.
#[derive(Debug, Clone, Copy)]
enum WinogradGemm {
    /// `tuneXGemm`, with FP16 storage or not.
    XGemm { fp16_storage: bool },
    /// `tuneXGemm16`.
    XGemm16,
    /// `tuneHGemmWmma`.
    HGemmWmma,
}

impl WinogradGemm {
    /// MWG, NWG and KWG of the tuned parameters.
    fn work_group(self, cfg: &Params) -> (i32, i32, i32) {
        match self {
            Self::XGemm { .. } => (cfg.x_gemm.MWG, cfg.x_gemm.NWG, cfg.x_gemm.KWG),
            Self::XGemm16 => (cfg.x_gemm16.MWG, cfg.x_gemm16.NWG, cfg.x_gemm16.KWG),
            Self::HGemmWmma => (
                cfg.h_gemm_wmma.MWG,
                cfg.h_gemm_wmma.NWG,
                cfg.h_gemm_wmma.KWG,
            ),
        }
    }

    /// Whether the buffers hold halves.
    fn half(self) -> bool {
        match self {
            Self::XGemm { fp16_storage } => fp16_storage,
            Self::XGemm16 | Self::HGemmWmma => true,
        }
    }

    /// The program's name, source, options and kernel.
    fn program(self, cfg: &Params) -> (&'static str, &'static str, String, &'static str) {
        match self {
            Self::XGemm { fp16_storage } => (
                "xgemmProgram",
                k::XGEMM,
                cfg.x_gemm.compile_options()
                    + if fp16_storage {
                        FP16_STORAGE_DEFINE
                    } else {
                        ""
                    },
                "XgemmBatched",
            ),
            Self::XGemm16 => (
                "xgemmProgram",
                k::XGEMM,
                cfg.x_gemm16.compile_options() + FP16_STORAGE_DEFINE + FP16_COMPUTE_DEFINE,
                "XgemmBatched",
            ),
            Self::HGemmWmma => (
                "hgemmWmmaProgram",
                k::HGEMM_WMMA,
                cfg.h_gemm_wmma.compile_options() + FP16_STORAGE_DEFINE,
                "hgemmWmmaBatched",
            ),
        }
    }

    /// The prefix of the seeds of the random input and filter.
    fn seed_prefix(self) -> &'static str {
        match self {
            Self::XGemm { .. } | Self::XGemm16 => "tuneXGemm3x3",
            Self::HGemmWmma => "tuneHGemmWmma3x3",
        }
    }
}

/// Which of `xGemm` and `xGemm16` a tuning changes.
type XGemmField = fn(&mut Params) -> &mut XGemmParams;

fn x_gemm_of(p: &mut Params) -> &mut XGemmParams {
    &mut p.x_gemm
}

fn x_gemm16_of(p: &mut Params) -> &mut XGemmParams {
    &mut p.x_gemm16
}

/// The field's value in `p`.
fn get_x_gemm(p: &Params, field: XGemmField) -> XGemmParams {
    let mut q = *p;
    *field(&mut q)
}

/// The candidate configs of KataGo's `tuneXGemm` and `tuneXGemm16`, whose lists are the same
/// for `xGemm` and `xGemm16`.
fn xgemm_configs(current_config: Params, full: bool, field: XGemmField) -> Vec<Params> {
    let mut configs = vec![current_config];
    let mut add = |values: &[i32], set: fn(&mut XGemmParams, i32)| {
        add_configs(&mut configs, |p, v| set(field(p), v), values);
    };
    if full {
        add(&[8, 16, 32, 64, 128], |p, v| p.MWG = v);
        add(&[8, 16, 32, 64, 128], |p, v| p.NWG = v);
        add(&[8, 16, 32], |p, v| p.KWG = v);
    } else {
        add(&[16, 32, 64], |p, v| p.MWG = v);
        add(&[16, 32, 64], |p, v| p.NWG = v);
        add(&[16, 32], |p, v| p.KWG = v);
    }
    add(&[8, 16, 32], |p, v| p.MDIMC = v);
    add(&[8, 16, 32], |p, v| p.NDIMC = v);
    add(&[8, 16, 32], |p, v| p.MDIMA = v);
    add(&[8, 16, 32], |p, v| p.NDIMB = v);
    if full {
        add(&[2, 8], |p, v| p.KWI = v);
        add(&[1, 2, 4, 8], |p, v| p.VWM = v);
        add(&[1, 2, 4, 8], |p, v| p.VWN = v);
    } else {
        add(&[2], |p, v| p.KWI = v);
        add(&[2, 4], |p, v| p.VWM = v);
        add(&[2, 4], |p, v| p.VWN = v);
    }
    add(&[0], |p, v| p.STRM = v);
    add(&[0], |p, v| p.STRN = v);
    add(&[0, 1], |p, v| p.SA = v);
    add(&[0, 1], |p, v| p.SB = v);
    filter_configs(&mut configs, |p| get_x_gemm(p, field).is_valid());
    if !full {
        filter_configs(&mut configs, |p| get_x_gemm(p, field).is_simple());
    }
    configs
}

/// KataGo `tuneXGemm` (`gemm` is `XGemm`) and `tuneXGemm16`: the best calls per second, or
/// `None` when the tuning failed, and the tuned config.
fn tune_xgemm(
    mut current_config: Params,
    untuned_config: &Params,
    env: &Env,
    out: &mut dyn Write,
    gemm: WinogradGemm,
) -> Result<(Option<f64>, Params), BackendError> {
    outln!(
        out,
        "------------------------------------------------------"
    );
    let field: XGemmField = match gemm {
        WinogradGemm::XGemm { fp16_storage } => {
            if fp16_storage {
                outln!(
                    out,
                    "Tuning xGemm for convolutions - trying with FP16 storage"
                );
            } else {
                outln!(out, "Tuning xGemm for convolutions");
            }
            x_gemm_of
        }
        WinogradGemm::XGemm16 => {
            outln!(out, "Tuning xGemm16 for convolutions");
            x_gemm16_of
        }
        WinogradGemm::HGemmWmma => unreachable!("tune_hgemm_wmma tunes hGemmWmma"),
    };

    let mut configs = xgemm_configs(current_config, env.full, field);
    shuffle_configs(&mut configs);

    let mut reference_config = current_config;
    *field(&mut reference_config) = get_x_gemm(untuned_config, field);

    let mut slightly_tuned_config = reference_config;
    let p = field(&mut slightly_tuned_config);
    p.MDIMC = 8;
    p.NDIMC = 8;
    p.MDIMA = 8;
    p.NDIMB = 8;
    let mut slightly_tuned_config2 = slightly_tuned_config;
    let p = field(&mut slightly_tuned_config2);
    p.MWG = 16;
    p.NWG = 16;
    p.KWG = 16;

    configs.insert(0, slightly_tuned_config2);
    configs.insert(0, slightly_tuned_config);
    configs.insert(0, current_config);

    let mut test =
        |cfg: &Params, compute_on_cpu: bool| test_winograd_gemm(env, gemm, cfg, compute_on_cpu);
    let judging = Judging {
        stop_on_reference_impl_fail: match gemm {
            WinogradGemm::XGemm { fp16_storage } => fp16_storage,
            _ => true,
        },
        error_tolerance_scale: 0.005,
    };
    let get_desc: fn(&Params) -> String = match gemm {
        WinogradGemm::XGemm { .. } => |cfg| cfg.x_gemm.desc(),
        _ => |cfg| cfg.x_gemm16.desc(),
    };
    let best = test_all_configs(
        judging,
        &configs,
        &mut current_config,
        reference_config,
        out,
        env.verbose,
        get_desc,
        &mut test,
    )?;
    Ok((best, current_config))
}

/// KataGo `tuneHGemmWmma`: the best calls per second, or `None` when the tuning failed, and
/// the tuned config.
fn tune_hgemm_wmma(
    mut current_config: Params,
    untuned_config: &Params,
    env: &Env,
    out: &mut dyn Write,
) -> Result<(Option<f64>, Params), BackendError> {
    outln!(
        out,
        "------------------------------------------------------"
    );
    outln!(out, "Tuning hGemmWmma for convolutions");

    let mut configs = vec![current_config];
    if env.full {
        add_configs(
            &mut configs,
            |p, v| p.h_gemm_wmma.MWG = v,
            &[16, 32, 64, 128],
        );
        add_configs(
            &mut configs,
            |p, v| p.h_gemm_wmma.NWG = v,
            &[16, 32, 64, 128],
        );
    } else {
        add_configs(&mut configs, |p, v| p.h_gemm_wmma.MWG = v, &[16, 32, 64]);
        add_configs(&mut configs, |p, v| p.h_gemm_wmma.NWG = v, &[16, 32, 64]);
    }
    add_configs(&mut configs, |p, v| p.h_gemm_wmma.KWG = v, &[16, 32, 64]);
    add_configs(
        &mut configs,
        |p, v| p.h_gemm_wmma.MWAVE = v,
        &[8, 16, 32, 64],
    );
    add_configs(
        &mut configs,
        |p, v| p.h_gemm_wmma.NWAVE = v,
        &[8, 16, 32, 64],
    );
    add_configs(&mut configs, |p, v| p.h_gemm_wmma.MWARP = v, &[8, 16, 32]);
    add_configs(&mut configs, |p, v| p.h_gemm_wmma.NWARP = v, &[8, 16, 32]);
    if env.full {
        add_configs(&mut configs, |p, v| p.h_gemm_wmma.VWM = v, &[2, 4, 8]);
        add_configs(&mut configs, |p, v| p.h_gemm_wmma.VWN = v, &[2, 4, 8]);
    } else {
        add_configs(&mut configs, |p, v| p.h_gemm_wmma.VWM = v, &[2, 4]);
        add_configs(&mut configs, |p, v| p.h_gemm_wmma.VWN = v, &[2, 4]);
    }
    add_configs(&mut configs, |p, v| p.h_gemm_wmma.SA = v, &[0, 1]);
    add_configs(&mut configs, |p, v| p.h_gemm_wmma.SB = v, &[0, 1]);
    filter_configs(&mut configs, |p| p.h_gemm_wmma.is_valid());
    if !env.full {
        filter_configs(&mut configs, |p| p.h_gemm_wmma.is_simple());
    }
    shuffle_configs(&mut configs);

    let mut reference_config = current_config;
    reference_config.h_gemm_wmma = untuned_config.h_gemm_wmma;
    configs.insert(0, current_config);

    let mut test = |cfg: &Params, compute_on_cpu: bool| {
        test_winograd_gemm(env, WinogradGemm::HGemmWmma, cfg, compute_on_cpu)
    };
    let judging = Judging {
        stop_on_reference_impl_fail: true,
        error_tolerance_scale: 0.002,
    };
    let best = test_all_configs(
        judging,
        &configs,
        &mut current_config,
        reference_config,
        out,
        env.verbose,
        |cfg| cfg.h_gemm_wmma.desc(),
        &mut test,
    )?;
    Ok((best, current_config))
}

/// The test of `tuneXGemm`, `tuneXGemm16` and `tuneHGemmWmma`, in Winograd tile space: input
/// `[inTileXYSize, inChannelsPadded, numTilesTotalPadded]`, filter `[inTileXYSize,
/// outChannelsPadded, inChannelsPadded]`, output `[inTileXYSize, outChannelsPadded,
/// numTilesTotalPadded]`, batched over the `inTileXYSize` dimension.
fn test_winograd_gemm(
    env: &Env,
    gemm: WinogradGemm,
    cfg: &Params,
    compute_on_cpu: bool,
) -> Result<(TuneAccums, Vec<f32>), BackendError> {
    let mut accums = TuneAccums::default();
    let (name, source, options, kernel_name) = gemm.program(cfg);
    let (_program, kernel) =
        kernel_or_bad!(compile_kernel(env, name, source, &options, kernel_name));

    let conv = &cfg.conv3x3;
    let num_tiles_x = (env.nn_x_len + conv.OUTTILE_XSIZE - 1) / conv.OUTTILE_XSIZE;
    let num_tiles_y = (env.nn_y_len + conv.OUTTILE_YSIZE - 1) / conv.OUTTILE_YSIZE;
    let num_tiles_total = env.batch_size * num_tiles_x * num_tiles_y;
    let in_tile_xy_size = conv.INTILE_XSIZE * conv.INTILE_YSIZE;

    // These are for 3x3 convs
    let tune_cases = get_gemm_tune_cases(env.model_info, false, true);
    let max_channels = get_max_channels_from_tune_cases(&tune_cases);

    let (mwg, nwg, kwg) = gemm.work_group(cfg);
    let num_tiles_total_padded = round_up(num_tiles_total, mwg);
    let max_out_channels_padded = round_up(max_channels, nwg);
    let max_in_channels_padded = round_up(max_channels, kwg);

    let output_num_floats_upper_bound =
        num_tiles_total_padded * max_out_channels_padded * in_tile_xy_size;
    // Input and filter are unstructured (i.e. shapeless), they're simply filled with as much
    // data as the largest rep could need and different reps may slice them differently.
    let half = gemm.half();
    let (input, input_vec) = random_read_only_3d_padded_buffer(
        half,
        &format!("{}Input", gemm.seed_prefix()),
        env.context,
        Padded3d {
            batch_size: in_tile_xy_size,
            y_size: max_channels,
            y_size_padded: max_in_channels_padded,
            x_size: num_tiles_total,
            x_size_padded: num_tiles_total_padded,
        },
        1.0,
    )?;
    let (filter, filter_vec) = random_read_only_3d_padded_buffer(
        half,
        &format!("{}Filter", gemm.seed_prefix()),
        env.context,
        Padded3d {
            batch_size: in_tile_xy_size,
            y_size: max_channels,
            y_size_padded: max_in_channels_padded,
            x_size: max_channels,
            x_size_padded: max_out_channels_padded,
        },
        1.0 / f64::from(max_channels * 3 * 3).sqrt(),
    )?;
    let output = create_zeros(env.context, output_num_floats_upper_bound, half)?;
    let num_to_record = tune_cases.len();
    let reps = num_to_record * 3;
    let mut ret = Vec::new();
    for i in 0..reps {
        let tc = tune_cases[i % num_to_record];
        let out_channels_padded = round_up(tc.out_channels, nwg);
        let in_channels_padded = round_up(tc.in_channels, kwg);
        let padded_len = (in_tile_xy_size * out_channels_padded * num_tiles_total_padded) as usize;
        let compact = |ret: &mut Vec<f32>, padded: &[f32]| {
            compact_into(
                ret,
                padded,
                in_tile_xy_size,
                (tc.out_channels, out_channels_padded),
                (num_tiles_total, num_tiles_total_padded),
            );
        };

        if compute_on_cpu {
            if i >= num_to_record {
                continue;
            }
            // Compute into a temporary padded buffer and then compact out the padding.
            let mut padded = vec![0.0; padded_len];
            cpu_batched_mat_mul(
                &input_vec,
                &filter_vec,
                &mut padded,
                in_tile_xy_size,
                num_tiles_total_padded,
                out_channels_padded,
                in_channels_padded,
                num_tiles_total_padded * in_channels_padded,
                out_channels_padded * in_channels_padded,
                num_tiles_total_padded * out_channels_padded,
            );
            compact(&mut ret, &padded);
            continue;
        }

        let mut event = ptr::null_mut();
        let err = match gemm {
            WinogradGemm::XGemm { .. } | WinogradGemm::XGemm16 => do_batched_xgemm_km_kn_nm(
                kernel.0,
                env.queue,
                if matches!(gemm, WinogradGemm::XGemm16) {
                    &cfg.x_gemm16
                } else {
                    &cfg.x_gemm
                },
                num_tiles_total_padded,
                out_channels_padded,
                in_channels_padded,
                input.0,
                filter.0,
                output.0,
                in_tile_xy_size,
                Some(&mut event),
            ),
            WinogradGemm::HGemmWmma => do_batched_hgemm_wmma_km_kn_nm(
                kernel.0,
                env.queue,
                cfg,
                num_tiles_total_padded,
                out_channels_padded,
                in_channels_padded,
                input.0,
                filter.0,
                output.0,
                in_tile_xy_size,
                Some(&mut event),
            ),
        };
        accums.count_result_and_free_event(err, event, tc.weight)?;
        if accums.bad {
            break; // if things are bad doesn't matter if ret is shorter.
        }
        if i < num_to_record {
            // Read back the padded output and compact out the padding.
            let mut padded = vec![0.0; padded_len];
            blocking_read_buffer_maybe_half(env.queue, output.0, &mut padded, half)?;
            compact(&mut ret, &padded);
        }
    }
    Ok((accums, ret))
}

// ---------------------------------------------------------------------------------------------
// hGemmWmmaNCHW

/// KataGo `tuneHGemmWmmaNCHW`: the best calls per second, or `None` when the tuning failed,
/// and the tuned config.
fn tune_hgemm_wmma_nchw(
    mut current_config: Params,
    untuned_config: &Params,
    env: &Env,
    out: &mut dyn Write,
) -> Result<(Option<f64>, Params), BackendError> {
    outln!(
        out,
        "------------------------------------------------------"
    );
    outln!(out, "Tuning hGemmWmmaNCHW for 1x1 convolutions");

    let mut configs = vec![current_config];
    if env.full {
        add_configs(
            &mut configs,
            |p, v| p.h_gemm_wmma_nchw.MWG = v,
            &[16, 32, 64, 128],
        );
    } else {
        add_configs(
            &mut configs,
            |p, v| p.h_gemm_wmma_nchw.MWG = v,
            &[16, 32, 64],
        );
    }
    add_configs(&mut configs, |p, v| p.h_gemm_wmma_nchw.NWG = v, &[16, 32]);
    add_configs(
        &mut configs,
        |p, v| p.h_gemm_wmma_nchw.KWG = v,
        &[16, 32, 64],
    );
    add_configs(
        &mut configs,
        |p, v| p.h_gemm_wmma_nchw.MWAVE = v,
        &[8, 16, 32, 64],
    );
    add_configs(
        &mut configs,
        |p, v| p.h_gemm_wmma_nchw.NWAVE = v,
        &[8, 16, 32],
    );
    add_configs(&mut configs, |p, v| p.h_gemm_wmma_nchw.MWARP = v, &[8, 16]);
    add_configs(&mut configs, |p, v| p.h_gemm_wmma_nchw.NWARP = v, &[16, 32]);
    if env.full {
        add_configs(
            &mut configs,
            |p, v| p.h_gemm_wmma_nchw.VWM = v,
            &[1, 2, 4, 8],
        );
        add_configs(&mut configs, |p, v| p.h_gemm_wmma_nchw.VWN = v, &[2, 4, 8]);
    } else {
        add_configs(&mut configs, |p, v| p.h_gemm_wmma_nchw.VWM = v, &[1, 2, 4]);
        add_configs(&mut configs, |p, v| p.h_gemm_wmma_nchw.VWN = v, &[2, 4]);
    }
    add_configs(&mut configs, |p, v| p.h_gemm_wmma_nchw.SB = v, &[0, 1]);
    filter_configs(&mut configs, |p| p.h_gemm_wmma_nchw.is_valid());
    if !env.full {
        filter_configs(&mut configs, |p| p.h_gemm_wmma_nchw.is_simple());
    }
    shuffle_configs(&mut configs);

    let mut reference_config = current_config;
    {
        // The pad parameters are not tuned, and stay as they are.
        let (r, u) = (
            &mut reference_config.h_gemm_wmma_nchw,
            &untuned_config.h_gemm_wmma_nchw,
        );
        r.MWG = u.MWG;
        r.NWG = u.NWG;
        r.KWG = u.KWG;
        r.MWAVE = u.MWAVE;
        r.NWAVE = u.NWAVE;
        r.MWARP = u.MWARP;
        r.NWARP = u.NWARP;
        r.VWM = u.VWM;
        r.VWN = u.VWN;
        r.SB = u.SB;
    }
    configs.insert(0, current_config);

    let mut test =
        |cfg: &Params, compute_on_cpu: bool| test_hgemm_wmma_nchw(env, cfg, compute_on_cpu);
    let judging = Judging {
        stop_on_reference_impl_fail: true,
        error_tolerance_scale: 0.002,
    };
    let best = test_all_configs(
        judging,
        &configs,
        &mut current_config,
        reference_config,
        out,
        env.verbose,
        |cfg| cfg.h_gemm_wmma_nchw.desc(),
        &mut test,
    )?;
    Ok((best, current_config))
}

/// The test of `tuneHGemmWmmaNCHW`: input `[batchSize, inChannelsPadded, hwSize]` with
/// `hwSize` already padded, filter `[inChannelsPadded, outChannelsPadded]`, output
/// `[batchSize, outChannelsPadded, hwSize]`.
fn test_hgemm_wmma_nchw(
    env: &Env,
    cfg: &Params,
    compute_on_cpu: bool,
) -> Result<(TuneAccums, Vec<f32>), BackendError> {
    let mut accums = TuneAccums::default();
    let (_program, kernel) = kernel_or_bad!(compile_kernel(
        env,
        "hgemmWmmaNCHWProgram",
        k::HGEMM_WMMA_NCHW,
        &(cfg.h_gemm_wmma_nchw.compile_options() + FP16_STORAGE_DEFINE),
        "hgemmWmmaNCHW",
    ));

    // hGemmWmmaNCHW is used for transformer projections
    let tune_cases = get_gemm_tune_cases(env.model_info, true, false);
    let c_divisor = cfg.h_gemm_wmma_nchw.get_required_c_divisor();
    let max_channels = round_up(get_max_channels_from_tune_cases(&tune_cases), c_divisor);

    // Use paddedNNXYLen matching what the real code does. Use MAX_MWARP so the buffer works
    // for all MWARP values the tuner will try.
    let hw_size = round_up(
        env.nn_x_len * env.nn_y_len,
        16.max(HGemmWmmaNchwParams::MAX_MWARP),
    );
    let output_num_floats_upper_bound = env.batch_size * max_channels * hw_size;
    let (input, input_vec) = random_read_only_3d_padded_buffer(
        true,
        "tuneHGemmWmma3x3Input",
        env.context,
        Padded3d {
            batch_size: env.batch_size,
            y_size: max_channels,
            y_size_padded: max_channels,
            x_size: hw_size,
            x_size_padded: hw_size,
        },
        1.0,
    )?;
    let (filter, filter_vec) = random_read_only_3d_padded_buffer(
        true,
        "tuneHGemmWmma3x3Filter",
        env.context,
        Padded3d {
            batch_size: env.batch_size,
            y_size: max_channels,
            y_size_padded: max_channels,
            x_size: max_channels,
            x_size_padded: max_channels,
        },
        1.0 / f64::from(max_channels).sqrt(),
    )?;
    let output = create_read_write_buffer_half_zeros(env.context, output_num_floats_upper_bound)?;
    let num_to_record = tune_cases.len();
    let reps = num_to_record * 3;
    let mut ret = Vec::new();
    for i in 0..reps {
        let tc = tune_cases[i % num_to_record];
        let out_channels_padded = round_up(tc.out_channels, c_divisor);
        let in_channels_padded = round_up(tc.in_channels, c_divisor);
        let padded_len = (env.batch_size * out_channels_padded * hw_size) as usize;
        let compact = |ret: &mut Vec<f32>, padded: &[f32]| {
            compact_into(
                ret,
                padded,
                env.batch_size,
                (tc.out_channels, out_channels_padded),
                (hw_size, hw_size),
            );
        };

        if compute_on_cpu {
            if i >= num_to_record {
                continue;
            }
            // Compute into a temporary padded buffer and then compact out the padding.
            let mut padded = vec![0.0; padded_len];
            cpu_batched_mat_mul(
                &input_vec,
                &filter_vec,
                &mut padded,
                env.batch_size,
                hw_size,
                out_channels_padded,
                in_channels_padded,
                hw_size * in_channels_padded,
                0,
                hw_size * out_channels_padded,
            );
            compact(&mut ret, &padded);
            continue;
        }

        // WMMA matmul on pre-padded input (no separate pad step needed)
        let mut event = ptr::null_mut();
        let err = do_hgemm_wmma_nchw_icoc(
            kernel.0,
            env.queue,
            cfg,
            env.batch_size,
            in_channels_padded,
            hw_size,
            out_channels_padded,
            input.0,
            filter.0,
            output.0,
            Some(&mut event),
        );
        accums.count_result_and_free_event(err, event, tc.weight)?;
        if accums.bad {
            break; // if things are bad doesn't matter if ret is shorter.
        }
        if i < num_to_record {
            let mut padded = vec![0.0; padded_len];
            blocking_read_buffer_maybe_half(env.queue, output.0, &mut padded, true)?;
            compact(&mut ret, &padded);
        }
    }
    Ok((accums, ret))
}

// ---------------------------------------------------------------------------------------------
// The Winograd transform and untransform

/// KataGo `tuneTransform` (`untransform` false) and `tuneUntransform`: the tuned config.
fn tune_transform(
    mut current_config: Params,
    untuned_config: &Params,
    env: &Env,
    out: &mut dyn Write,
    maybe_fp16_compile_options: &str,
    untransform: bool,
) -> Result<Params, BackendError> {
    outln!(
        out,
        "------------------------------------------------------"
    );
    let mut configs = vec![current_config];
    if untransform {
        outln!(out, "Tuning winograd untransform for convolutions");
        if env.full {
            add_configs(
                &mut configs,
                |p, v| p.conv3x3.untrans_local_size0 = v,
                &[1, 2, 4, 8, 16, 32, 64],
            );
            add_configs(
                &mut configs,
                |p, v| p.conv3x3.untrans_local_size1 = v,
                &[1, 2, 4, 8, 16, 32, 64],
            );
            add_configs(
                &mut configs,
                |p, v| p.conv3x3.untrans_local_size2 = v,
                &[1, 2, 4, 8, 16, 32],
            );
        } else {
            add_configs(
                &mut configs,
                |p, v| p.conv3x3.untrans_local_size0 = v,
                &[1, 2, 8, 16, 32],
            );
            add_configs(
                &mut configs,
                |p, v| p.conv3x3.untrans_local_size1 = v,
                &[1, 2, 4, 16, 32],
            );
            add_configs(
                &mut configs,
                |p, v| p.conv3x3.untrans_local_size2 = v,
                &[1, 2, 4, 8, 16],
            );
        }
    } else {
        outln!(out, "Tuning winograd transform for convolutions");
        add_configs(
            &mut configs,
            |p, v| p.conv3x3.trans_local_size0 = v,
            &[1, 2, 4, 8, 16, 32, 64, 128],
        );
        if env.full {
            add_configs(
                &mut configs,
                |p, v| p.conv3x3.trans_local_size1 = v,
                &[1, 2, 4, 8, 16, 32, 64],
            );
        } else {
            add_configs(
                &mut configs,
                |p, v| p.conv3x3.trans_local_size1 = v,
                &[1, 2, 4, 8, 16, 32],
            );
        }
    }
    filter_configs(&mut configs, |p| p.conv3x3.is_valid());
    shuffle_configs(&mut configs);
    configs.insert(0, current_config);

    let mut reference_config = current_config;
    let u = &untuned_config.conv3x3;
    if untransform {
        reference_config.conv3x3.untrans_local_size0 = u.untrans_local_size0;
        reference_config.conv3x3.untrans_local_size1 = u.untrans_local_size1;
        reference_config.conv3x3.untrans_local_size2 = u.untrans_local_size2;
    } else {
        reference_config.conv3x3.trans_local_size0 = u.trans_local_size0;
        reference_config.conv3x3.trans_local_size1 = u.trans_local_size1;
    }

    let mut test = |cfg: &Params, compute_on_cpu: bool| {
        test_transform(
            env,
            cfg,
            compute_on_cpu,
            maybe_fp16_compile_options,
            untransform,
        )
    };
    let judging = Judging {
        stop_on_reference_impl_fail: false,
        error_tolerance_scale: 0.005,
    };
    let get_desc: fn(&Params) -> String = if untransform {
        |cfg| cfg.conv3x3.untrans_desc()
    } else {
        |cfg| cfg.conv3x3.trans_desc()
    };
    let best = test_all_configs(
        judging,
        &configs,
        &mut current_config,
        reference_config,
        out,
        env.verbose,
        get_desc,
        &mut test,
    )?;
    if best.is_none() {
        let what = if untransform {
            "untransform"
        } else {
            "transform"
        };
        return Err(BackendError(format!(
            "Tuning winograd {what} failed - could not find any working configuration"
        )));
    }
    Ok(current_config)
}

/// The test of `tuneTransform` (input NCHW spatial, output in Winograd tile space) and
/// `tuneUntransform` (the other way).
fn test_transform(
    env: &Env,
    cfg: &Params,
    compute_on_cpu: bool,
    maybe_fp16_compile_options: &str,
    untransform: bool,
) -> Result<(TuneAccums, Vec<f32>), BackendError> {
    // No CPU baseline - this tuner only varies workgroup parallelism sizes, so all configs
    // produce identical numerical results. The first GPU config serves as the reference.
    if compute_on_cpu {
        return Ok((TuneAccums::failed(0, String::new()), Vec::new()));
    }
    let mut accums = TuneAccums::default();
    let options = cfg.conv3x3.compile_options() + maybe_fp16_compile_options;
    let (_program, kernel) = kernel_or_bad!(if untransform {
        compile_kernel(
            env,
            "winogradConv3x3NCHWUntransformProgram",
            k::WINOGRAD_UNTRANSFORM_NCHW,
            &options,
            "untransform",
        )
    } else {
        compile_kernel(
            env,
            "winogradConv3x3NCHWTransformProgram",
            k::WINOGRAD_TRANSFORM_NCHW,
            &options,
            "transform",
        )
    });

    let conv_size = 3;
    let num_tiles_x = (env.nn_x_len + cfg.conv3x3.OUTTILE_XSIZE - 1) / cfg.conv3x3.OUTTILE_XSIZE;
    let num_tiles_y = (env.nn_y_len + cfg.conv3x3.OUTTILE_YSIZE - 1) / cfg.conv3x3.OUTTILE_YSIZE;
    let num_tiles_total = env.batch_size * num_tiles_x * num_tiles_y;
    let in_tile_xy_size = cfg.conv3x3.INTILE_XSIZE * cfg.conv3x3.INTILE_YSIZE;
    let max_channels = max_channels_3x3(env.model_info);

    let m_padding_mult = cfg.get_xgemm_m_padding_mult(
        cfg.should_use_fp16_compute,
        cfg.should_use_fp16_tensor_cores,
    );
    let channel_padding_mult = if untransform {
        cfg.get_xgemm_n_padding_mult(
            cfg.should_use_fp16_compute,
            cfg.should_use_fp16_tensor_cores,
        )
    } else {
        cfg.get_xgemm_k_padding_mult(
            cfg.should_use_fp16_compute,
            cfg.should_use_fp16_tensor_cores,
        )
    };

    // The spatial side is [batchSize, channels, nnYLen, nnXLen], the tile side
    // [inTileXSize*inTileYSize, channelsPadded, numTilesTotalPadded].
    let padded_nn_xy_len = cfg.get_padded_nn_xy_len(
        env.nn_x_len,
        env.nn_y_len,
        cfg.can_use_fp16_tensor_cores_for_1x1,
    );
    let spatial_num_floats = env.batch_size * padded_nn_xy_len * max_channels;
    let tile_num_floats = round_up(num_tiles_total, m_padding_mult)
        * round_up(max_channels, channel_padding_mult)
        * in_tile_xy_size;
    let (input_num_floats, output_num_floats) = if untransform {
        (tile_num_floats, spatial_num_floats)
    } else {
        (spatial_num_floats, tile_num_floats)
    };

    let half = cfg.should_use_fp16_storage;
    let seed = if untransform {
        "tune3x3UntransInput"
    } else {
        "tune3x3TransInput"
    };
    let (input, _input_vec) = random_buffer(half, seed, env.context, input_num_floats, 1.0)?;
    let output = create_zeros(env.context, output_num_floats, half)?;

    let reps = 20;
    let num_to_record = 10;
    let mut ret = Vec::new();
    for i in 0..reps {
        let channels = match i % num_to_record {
            0 | 1 | 4 | 7 => env.model_info.trunk_num_channels,
            2 | 5 | 8 => env.model_info.mid_num_channels,
            _ => max_channels,
        };
        // Weight 0 on first kernel call to warm up
        let weight = warmup_weight(i, num_to_record);
        let shape = WinogradShape {
            nn_x_len: env.nn_x_len,
            nn_y_len: env.nn_y_len,
            xy_stride: padded_nn_xy_len,
            batch_size: env.batch_size,
            num_tiles_x,
            num_tiles_y,
            batch_num_tiles_pad_multiple: m_padding_mult,
            conv_size,
        };
        let mut event = ptr::null_mut();
        let err = if untransform {
            do_winograd_untransform(
                kernel.0,
                env.queue,
                cfg,
                input.0,
                output.0,
                shape,
                channels,
                channel_padding_mult,
                Some(&mut event),
            )
        } else {
            do_winograd_transform(
                kernel.0,
                env.queue,
                cfg,
                input.0,
                output.0,
                shape,
                channels,
                channel_padding_mult,
                Some(&mut event),
            )
        };
        accums.count_result_and_free_event(err, event, weight)?;
        if accums.bad {
            break;
        }
        if i < num_to_record {
            read_append(env.queue, &output, output_num_floats, half, &mut ret)?;
        }
    }
    Ok((accums, ret))
}

// ---------------------------------------------------------------------------------------------
// Global pooling

/// KataGo `tuneGPool`: the tuned config.
fn tune_gpool(
    mut current_config: Params,
    untuned_config: &Params,
    env: &Env,
    out: &mut dyn Write,
    maybe_fp16_compile_options: &str,
) -> Result<Params, BackendError> {
    outln!(
        out,
        "------------------------------------------------------"
    );
    outln!(out, "Tuning global pooling strides");

    let powers_of_two_up_to = |n: i32| -> Vec<i32> {
        std::iter::successors(Some(1), |i| Some(i * 2))
            .take_while(|&i| i <= n)
            .collect()
    };

    let num_channels = env.model_info.gpool_num_channels;
    let mut configs = vec![current_config];
    if env.full {
        add_configs(
            &mut configs,
            |p, v| p.g_pool.XYSTRIDE = v,
            &[1, 2, 4, 8, 16, 32, 64],
        );
        add_configs(
            &mut configs,
            |p, v| p.g_pool.CHANNELSTRIDE = v,
            &powers_of_two_up_to(64.min(num_channels)),
        );
    } else {
        add_configs(
            &mut configs,
            |p, v| p.g_pool.XYSTRIDE = v,
            &[1, 2, 4, 8, 16, 32],
        );
        add_configs(
            &mut configs,
            |p, v| p.g_pool.CHANNELSTRIDE = v,
            &powers_of_two_up_to(32.min(num_channels)),
        );
    }
    add_configs(
        &mut configs,
        |p, v| p.g_pool.BATCHSTRIDE = v,
        &powers_of_two_up_to(4.min(env.batch_size)),
    );
    filter_configs(&mut configs, |p| p.g_pool.is_valid());
    shuffle_configs(&mut configs);
    configs.insert(0, current_config);

    let mut reference_config = current_config;
    reference_config.g_pool = untuned_config.g_pool;

    // Input [batchSize, numChannels, nnYLen*nnXLen] (NCHW spatial), mask [batchSize,
    // nnYLen*nnXLen] (all 1.0 for tuning), output [batchSize, 3, numChannels].
    let padded_nn_xy_len = current_config.get_padded_nn_xy_len(
        env.nn_x_len,
        env.nn_y_len,
        current_config.can_use_fp16_tensor_cores_for_1x1,
    );
    let input_num_floats = env.batch_size * padded_nn_xy_len * num_channels;
    let output_num_floats = env.batch_size * num_channels * 3;
    // Pre-generate input so CPU baseline can use it
    let gpool_input_vec = random_floats("tuneGPoolInput", input_num_floats);

    let mut test = |cfg: &Params,
                    compute_on_cpu: bool|
     -> Result<(TuneAccums, Vec<f32>), BackendError> {
        let mut accums = TuneAccums::default();
        let num_to_record = 10;
        let mut ret = Vec::new();
        if compute_on_cpu {
            // GPool only varies parallelism parameters, so all configs produce identical
            // results. CPU baseline provides an independent correctness check.
            ret.resize((output_num_floats * num_to_record) as usize, 0.0);
            for chunk in ret.chunks_mut(output_num_floats as usize) {
                cpu_gpool(
                    &gpool_input_vec,
                    chunk,
                    env.batch_size,
                    num_channels,
                    padded_nn_xy_len,
                    padded_nn_xy_len as f32,
                );
            }
            return Ok((accums, ret));
        }
        let (_program, kernel) = kernel_or_bad!(compile_kernel(
            env,
            "gPoolChannelsNCHWMaskProgram",
            k::G_POOL_CHANNELS_NCHW_MASK,
            &(cfg.g_pool.compile_options() + maybe_fp16_compile_options),
            "gPoolChannelsNCHWMask",
        ));
        let half = cfg.should_use_fp16_storage;
        let (input, _) = random_buffer(half, "tuneGPoolInput", env.context, input_num_floats, 1.0)?;
        let mask = if half {
            constant_read_only_buffer_half(env.context, env.batch_size * padded_nn_xy_len, 1.0)?
        } else {
            constant_read_only_buffer_float(env.context, env.batch_size * padded_nn_xy_len, 1.0)?
        };
        let mask_sum =
            constant_read_only_buffer_float(env.context, env.batch_size, padded_nn_xy_len as f32)?;
        let output = create_read_write_buffer_float_zeros(env.context, output_num_floats)?;

        let reps = 20;
        for i in 0..reps {
            let mut event = ptr::null_mut();
            let err = perform_gpool_mask(
                kernel.0,
                env.queue,
                cfg,
                env.batch_size,
                num_channels,
                padded_nn_xy_len,
                input.0,
                output.0,
                mask.0,
                mask_sum.0,
                Some(&mut event),
            );
            // Weight 0 on first kernel call to warm up
            accums.count_result_and_free_event(err, event, warmup_weight(i, num_to_record))?;
            if accums.bad {
                break;
            }
            if i < num_to_record {
                read_append(env.queue, &output, output_num_floats, false, &mut ret)?;
            }
        }
        Ok((accums, ret))
    };
    let judging = Judging {
        stop_on_reference_impl_fail: false,
        error_tolerance_scale: 0.005,
    };
    let best = test_all_configs(
        judging,
        &configs,
        &mut current_config,
        reference_config,
        out,
        env.verbose,
        |cfg| cfg.g_pool.desc(),
        &mut test,
    )?;
    if best.is_none() {
        return Err(BackendError(
            "Tuning global pooling failed - could not find any working configuration".to_owned(),
        ));
    }
    Ok(current_config)
}

// ---------------------------------------------------------------------------------------------
// The transformer's attention and RMS norm

/// KataGo `cpuAttention`: the CPU reference of scaled dot-product attention, matching the
/// naive attention kernel exactly. Row-major shapes: Q `[batchSize*numHeads, headDim, seqLen]`,
/// K `[batchSize*numKVHeads, headDim, seqLen]`, V `[batchSize*numKVHeads, vHeadDim, seqLen]`,
/// output `[batchSize*numHeads, vHeadDim, seqLen]`; the mask is all 1.0.
#[expect(clippy::too_many_arguments, reason = "as KataGo's function")]
fn cpu_attention(
    q_vec: &[f32],
    k_vec: &[f32],
    v_vec: &[f32],
    out_base: &mut [f32],
    batch_size: i32,
    num_heads: i32,
    num_kv_heads: i32,
    head_dim: i32,
    v_head_dim: i32,
    seq_len: i32,
    scale: f32,
) {
    let (head_dim, v_head_dim, seq_len) =
        (head_dim as usize, v_head_dim as usize, seq_len as usize);
    for bh in 0..(batch_size * num_heads) as usize {
        let n = bh / num_heads as usize;
        let h = bh % num_heads as usize;
        let kvh = h / (num_heads / num_kv_heads) as usize;
        let kv_base = n * num_kv_heads as usize + kvh;
        for q_pos in 0..seq_len {
            // Online softmax over key positions
            let mut running_max = -1e30f32;
            let mut running_sum = 0.0f32;
            let mut acc = vec![0.0f32; v_head_dim];
            for k_pos in 0..seq_len {
                let mut dot = 0.0f32;
                for d in 0..head_dim {
                    let q_val = q_vec[(bh * head_dim + d) * seq_len + q_pos];
                    let k_val = k_vec[(kv_base * head_dim + d) * seq_len + k_pos];
                    dot += q_val * k_val;
                }
                dot *= scale;
                let new_max = running_max.max(dot);
                let exp_old_max = (running_max - new_max).exp();
                let exp_cur = (dot - new_max).exp();
                acc.iter_mut().for_each(|a| *a *= exp_old_max);
                running_sum = running_sum * exp_old_max + exp_cur;
                running_max = new_max;
                for (d, a) in acc.iter_mut().enumerate() {
                    let v_val = v_vec[(kv_base * v_head_dim + d) * seq_len + k_pos];
                    *a += exp_cur * v_val;
                }
            }
            let inv_sum = if running_sum > 0.0 {
                1.0 / running_sum
            } else {
                0.0
            };
            for (d, a) in acc.iter().enumerate() {
                out_base[(bh * v_head_dim + d) * seq_len + q_pos] = a * inv_sum;
            }
        }
    }
}

/// The shapes of `tuneTransformerAttention`'s test.
#[derive(Clone, Copy)]
struct AttnShape {
    head_dim: i32,
    v_head_dim: i32,
    num_heads: i32,
    num_kv_heads: i32,
    seq_len: i32,
}

/// KataGo `tuneTransformerAttention`: the tuned config. Nets without transformer blocks keep
/// the current config.
fn tune_transformer_attention(
    mut current_config: Params,
    untuned_config: &Params,
    env: &Env,
    out: &mut dyn Write,
    maybe_fp16_compile_options: &str,
) -> Result<Params, BackendError> {
    let mi = env.model_info;
    // Skip if not a transformer model
    if mi.transformer_head_dim <= 0 {
        return Ok(current_config);
    }
    outln!(
        out,
        "------------------------------------------------------"
    );
    outln!(out, "Tuning transformer attention kernel");

    let shape = AttnShape {
        head_dim: mi.transformer_head_dim,
        v_head_dim: mi.transformer_v_head_dim,
        num_heads: mi.transformer_num_heads,
        num_kv_heads: mi.transformer_num_kv_heads,
        seq_len: current_config.get_padded_nn_xy_len(
            env.nn_x_len,
            env.nn_y_len,
            current_config.can_use_fp16_tensor_cores_for_1x1,
        ),
    };

    let mut configs = vec![current_config];
    // Add tiled configs with different block sizes
    let t = |f: fn(&mut Params, i32)| f;
    if env.full {
        add_configs(
            &mut configs,
            t(|p, v| p.transformer.USE_TILED_ATTN = v),
            &[0, 1],
        );
        add_configs(
            &mut configs,
            t(|p, v| p.transformer.ATTN_BLOCK_Q = v),
            &[8, 16, 32, 64, 128, 256],
        );
        add_configs(
            &mut configs,
            t(|p, v| p.transformer.ATTN_BLOCK_KV = v),
            &[8, 16, 32, 64, 128],
        );
        add_configs(
            &mut configs,
            t(|p, v| p.transformer.Q_PER_THREAD = v),
            &[1, 2, 4, 8],
        );
    } else {
        add_configs(
            &mut configs,
            t(|p, v| p.transformer.USE_TILED_ATTN = v),
            &[0, 1],
        );
        add_configs(
            &mut configs,
            t(|p, v| p.transformer.ATTN_BLOCK_Q = v),
            &[16, 32, 64, 128, 256],
        );
        add_configs(
            &mut configs,
            t(|p, v| p.transformer.ATTN_BLOCK_KV = v),
            &[16, 32, 64, 128],
        );
        add_configs(
            &mut configs,
            t(|p, v| p.transformer.Q_PER_THREAD = v),
            &[1, 2, 4],
        );
    }
    filter_configs(&mut configs, |p| p.transformer.is_valid());
    shuffle_configs(&mut configs);
    configs.insert(0, current_config);

    let mut reference_config = current_config;
    reference_config.transformer = untuned_config.transformer;

    let batch_size = env.batch_size;
    let q_size = batch_size * shape.num_heads * shape.head_dim * shape.seq_len;
    let k_size = batch_size * shape.num_kv_heads * shape.head_dim * shape.seq_len;
    let v_size = batch_size * shape.num_kv_heads * shape.v_head_dim * shape.seq_len;
    let out_size = batch_size * shape.num_heads * shape.v_head_dim * shape.seq_len;
    let scale = 1.0f32 / (shape.head_dim as f32).sqrt();

    // Pre-generate random input so CPU baseline uses the same data
    let attn_q_vec = random_floats("tuneAttnQ", q_size);
    let attn_k_vec = random_floats("tuneAttnK", k_size);
    let attn_v_vec = random_floats("tuneAttnV", v_size);

    let mut test =
        |cfg: &Params, compute_on_cpu: bool| -> Result<(TuneAccums, Vec<f32>), BackendError> {
            if compute_on_cpu {
                let num_to_record = 6;
                // Compute once, replicate for all recorded slots (same input each time)
                let mut one = vec![0.0f32; out_size as usize];
                cpu_attention(
                    &attn_q_vec,
                    &attn_k_vec,
                    &attn_v_vec,
                    &mut one,
                    batch_size,
                    shape.num_heads,
                    shape.num_kv_heads,
                    shape.head_dim,
                    shape.v_head_dim,
                    shape.seq_len,
                    scale,
                );
                return Ok((TuneAccums::default(), one.repeat(num_to_record)));
            }
            test_transformer_attention(env, cfg, maybe_fp16_compile_options, shape, scale)
        };
    let judging = Judging {
        stop_on_reference_impl_fail: false,
        error_tolerance_scale: 0.005,
    };
    let best = test_all_configs(
        judging,
        &configs,
        &mut current_config,
        reference_config,
        out,
        env.verbose,
        |cfg| cfg.transformer.desc(),
        &mut test,
    )?;
    if best.is_none() {
        return Err(BackendError(
            "Tuning transformer attention failed - could not find any working configuration"
                .to_owned(),
        ));
    }
    Ok(current_config)
}

/// The GPU test of `tuneTransformerAttention`.
fn test_transformer_attention(
    env: &Env,
    cfg: &Params,
    maybe_fp16_compile_options: &str,
    shape: AttnShape,
    scale: f32,
) -> Result<(TuneAccums, Vec<f32>), BackendError> {
    let mut accums = TuneAccums::default();
    let reps = 12;
    let num_to_record = 6;
    let tiled = cfg.transformer.USE_TILED_ATTN != 0;

    // Choose which kernel to compile based on USE_TILED_ATTN
    let mut compile_opts = maybe_fp16_compile_options.to_owned();
    compile_opts += &format!(" -DATTN_HEAD_DIM={}", shape.head_dim);
    compile_opts += &format!(" -DATTN_V_HEAD_DIM={}", shape.v_head_dim);
    if tiled {
        compile_opts += &format!(" -DATTN_BLOCK_Q={}", cfg.transformer.ATTN_BLOCK_Q);
        compile_opts += &format!(" -DATTN_BLOCK_KV={}", cfg.transformer.ATTN_BLOCK_KV);
        compile_opts += &format!(" -DQ_PER_THREAD={}", cfg.transformer.Q_PER_THREAD);
    }
    let (kernel_source, kernel_name) = if tiled {
        (
            k::TRANSFORMER_SCALED_DOT_PRODUCT_ATTENTION,
            "scaledDotProductAttention",
        )
    } else {
        (
            k::TRANSFORMER_SCALED_DOT_PRODUCT_ATTENTION_NAIVE,
            "scaledDotProductAttentionNaive",
        )
    };
    let (_program, kernel) = kernel_or_bad!(compile_kernel(
        env,
        "tuneTransformerAttnProgram",
        kernel_source,
        &compile_opts,
        kernel_name,
    ));

    let batch_size = env.batch_size;
    let AttnShape {
        head_dim,
        v_head_dim,
        num_heads,
        num_kv_heads,
        seq_len,
    } = shape;
    let q_size = batch_size * num_heads * head_dim * seq_len;
    let k_size = batch_size * num_kv_heads * head_dim * seq_len;
    let v_size = batch_size * num_kv_heads * v_head_dim * seq_len;
    let out_size = batch_size * num_heads * v_head_dim * seq_len;
    let mask_size = batch_size * seq_len;
    let half = cfg.should_use_fp16_storage;
    let (q_buf, _) = random_buffer(half, "tuneAttnQ", env.context, q_size, 1.0)?;
    let (k_buf, _) = random_buffer(half, "tuneAttnK", env.context, k_size, 1.0)?;
    let (v_buf, _) = random_buffer(half, "tuneAttnV", env.context, v_size, 1.0)?;
    let mask_buf = if half {
        constant_read_only_buffer_half(env.context, mask_size, 1.0)?
    } else {
        constant_read_only_buffer_float(env.context, mask_size, 1.0)?
    };
    let out_buf = create_zeros(env.context, out_size, half)?;

    let mut ret = Vec::new();
    for i in 0..reps {
        // Weight 0 on first kernel call to warm up
        let weight = warmup_weight(i, num_to_record);
        set_args!(kernel.0;
            q_buf.0, k_buf.0, v_buf.0, out_buf.0, mask_buf.0, seq_len, num_heads, num_kv_heads,
            scale);
        let mut event = ptr::null_mut();
        let err = if tiled {
            let block_q = cfg.transformer.ATTN_BLOCK_Q as usize;
            let q_per_thread = cfg.transformer.Q_PER_THREAD as usize;
            let total_q_per_wg = block_q * q_per_thread;
            let num_q_groups = (seq_len as usize).div_ceil(total_q_per_wg);
            let global = [num_q_groups * block_q, (batch_size * num_heads) as usize];
            let local = [block_q, 1];
            enqueue(env.queue, kernel.0, &global, Some(&local), Some(&mut event))
        } else {
            let global = [
                round_up_to_multiple(seq_len as usize, 32),
                (batch_size * num_heads) as usize,
            ];
            enqueue(env.queue, kernel.0, &global, None, Some(&mut event))
        };
        accums.count_result_and_free_event(err, event, weight)?;
        if accums.bad {
            break;
        }
        if i < num_to_record {
            read_append(env.queue, &out_buf, out_size, half, &mut ret)?;
        }
    }
    Ok((accums, ret))
}

/// KataGo `tuneTransformerRMSNorm`: the tuned config. Nets without transformer blocks keep the
/// current config.
fn tune_transformer_rms_norm(
    mut current_config: Params,
    untuned_config: &Params,
    env: &Env,
    out: &mut dyn Write,
    maybe_fp16_compile_options: &str,
) -> Result<Params, BackendError> {
    // Skip if not a transformer model
    if env.model_info.transformer_head_dim <= 0 {
        return Ok(current_config);
    }
    outln!(
        out,
        "------------------------------------------------------"
    );
    outln!(out, "Tuning transformerRMSNorm");

    let mut configs = vec![current_config];
    let t = |f: fn(&mut Params, i32)| f;
    if env.full {
        add_configs(
            &mut configs,
            t(|p, v| p.transformer_rms_norm.WG_C_SIZE = v),
            &[32, 64, 128, 256, 512],
        );
        add_configs(
            &mut configs,
            t(|p, v| p.transformer_rms_norm.WG_XY_SIZE = v),
            &[1, 2, 4, 8, 16, 32],
        );
        add_configs(
            &mut configs,
            t(|p, v| p.transformer_rms_norm.C_PER_THREAD = v),
            &[1, 2, 4, 8, 16],
        );
    } else {
        add_configs(
            &mut configs,
            t(|p, v| p.transformer_rms_norm.WG_C_SIZE = v),
            &[32, 64, 128, 256],
        );
        add_configs(
            &mut configs,
            t(|p, v| p.transformer_rms_norm.WG_XY_SIZE = v),
            &[1, 2, 4, 8, 16],
        );
        add_configs(
            &mut configs,
            t(|p, v| p.transformer_rms_norm.C_PER_THREAD = v),
            &[1, 2, 4, 8],
        );
    }
    filter_configs(&mut configs, |p| p.transformer_rms_norm.is_valid());
    shuffle_configs(&mut configs);
    configs.insert(0, current_config);

    let mut reference_config = current_config;
    reference_config.transformer_rms_norm = untuned_config.transformer_rms_norm;

    let num_channels = env.model_info.trunk_num_channels;
    let padded_nn_xy_len = current_config.get_padded_nn_xy_len(
        env.nn_x_len,
        env.nn_y_len,
        current_config.can_use_fp16_tensor_cores_for_1x1,
    );
    let input_num_floats = env.batch_size * num_channels * padded_nn_xy_len;
    let output_num_floats = input_num_floats;
    let input_vec = random_floats("tuneTransformerRMSNormInput", input_num_floats);
    let weight_vec = random_floats("tuneTransformerRMSNormWeight", num_channels);

    let mut test =
        |cfg: &Params, compute_on_cpu: bool| -> Result<(TuneAccums, Vec<f32>), BackendError> {
            if compute_on_cpu {
                let one = cpu_transformer_rms_norm(
                    &input_vec,
                    &weight_vec,
                    env.batch_size,
                    num_channels,
                    padded_nn_xy_len,
                );
                return Ok((TuneAccums::default(), one.repeat(10)));
            }
            test_transformer_rms_norm(
                env,
                cfg,
                maybe_fp16_compile_options,
                (num_channels, padded_nn_xy_len),
                &weight_vec,
                output_num_floats,
            )
        };
    let judging = Judging {
        stop_on_reference_impl_fail: false,
        error_tolerance_scale: 0.05,
    };
    let best = test_all_configs(
        judging,
        &configs,
        &mut current_config,
        reference_config,
        out,
        env.verbose,
        |cfg| cfg.transformer_rms_norm.desc(),
        &mut test,
    )?;
    if best.is_none() {
        return Err(BackendError(
            "Tuning transformerRMSNorm failed - could not find any working configuration"
                .to_owned(),
        ));
    }
    Ok(current_config)
}

/// The CPU reference of `tuneTransformerRMSNorm`, for one repetition.
fn cpu_transformer_rms_norm(
    input_vec: &[f32],
    weight_vec: &[f32],
    batch_size: i32,
    num_channels: i32,
    xy_size: i32,
) -> Vec<f32> {
    let (c_len, xy_size) = (num_channels as usize, xy_size as usize);
    let mut out = vec![0.0; batch_size as usize * c_len * xy_size];
    for n in 0..batch_size as usize {
        for xy in 0..xy_size {
            // mask is 1.0
            let mut sum_sq = 0.0f32;
            for c in 0..c_len {
                let val = input_vec[(n * c_len + c) * xy_size + xy];
                sum_sq += val * val;
            }
            let rms = 1.0 / (sum_sq / num_channels as f32 + 1e-6).sqrt();
            for (c, w) in weight_vec.iter().enumerate() {
                let i = (n * c_len + c) * xy_size + xy;
                // Matches kernel: (val * rms * gamma + beta) * mask, with beta = 0 and maskVal = 1.0
                out[i] = input_vec[i] * rms * w + 0.0;
            }
        }
    }
    out
}

/// The GPU test of `tuneTransformerRMSNorm`.
fn test_transformer_rms_norm(
    env: &Env,
    cfg: &Params,
    maybe_fp16_compile_options: &str,
    (num_channels, padded_nn_xy_len): (i32, i32),
    weight_vec: &[f32],
    output_num_floats: i32,
) -> Result<(TuneAccums, Vec<f32>), BackendError> {
    let mut accums = TuneAccums::default();
    let xy_size = padded_nn_xy_len;
    let (_program, kernel) = kernel_or_bad!(compile_kernel(
        env,
        "tuneTransformerRMSNormProgram",
        k::TRANSFORMER_RMS_NORM,
        &(cfg.transformer_rms_norm.compile_options() + " " + maybe_fp16_compile_options),
        "transformerRMSNorm",
    ));
    let half = cfg.should_use_fp16_storage;
    let batch_size = env.batch_size;
    let input_num_floats = batch_size * num_channels * padded_nn_xy_len;
    let (input, _) = random_buffer(
        half,
        "tuneTransformerRMSNormInput",
        env.context,
        input_num_floats,
        1.0,
    )?;
    let mask = if half {
        constant_read_only_buffer_half(env.context, batch_size * padded_nn_xy_len, 1.0)?
    } else {
        constant_read_only_buffer_float(env.context, batch_size * padded_nn_xy_len, 1.0)?
    };
    let weight = create_read_only_buffer(env.context, &mut weight_vec.to_vec())?;
    // The shared transformerRMSNorm kernel takes a per-channel beta (bias); this norm has none,
    // so pass zeros.
    let beta = create_read_only_buffer(env.context, &mut vec![0.0f32; num_channels as usize])?;
    let output = create_read_write_buffer_float_zeros(env.context, output_num_floats)?;

    let wg_c_size = cfg.transformer_rms_norm.WG_C_SIZE as usize;
    let wg_xy_size = cfg.transformer_rms_norm.WG_XY_SIZE as usize;
    let num_xy_groups = (xy_size as usize).div_ceil(wg_xy_size);

    let reps = 20;
    let num_to_record = 10;
    let mut ret = Vec::new();
    for i in 0..reps {
        let tuner_epsilon2 = 1e-6f32;
        // Arg order must match the transformerRMSNorm kernel signature:
        // input, output, weight(gamma), beta, mask, nSize, cSize, xySize, epsilon
        set_args!(kernel.0;
            input.0, output.0, weight.0, beta.0, mask.0, batch_size, num_channels,
            padded_nn_xy_len, tuner_epsilon2);
        let global = [wg_c_size * wg_xy_size * num_xy_groups, batch_size as usize];
        let local = [wg_c_size * wg_xy_size, 1];
        let mut event = ptr::null_mut();
        let err = enqueue(env.queue, kernel.0, &global, Some(&local), Some(&mut event));
        accums.count_result_and_free_event(err, event, warmup_weight(i, num_to_record))?;
        if accums.bad {
            break;
        }
        if i < num_to_record {
            read_append(env.queue, &output, output_num_floats, half, &mut ret)?;
        }
    }
    Ok((accums, ret))
}

// ---------------------------------------------------------------------------------------------
// pointWise, addChannelBiasesNCHW and spatialRMSNorm

/// KataGo `tunePointWise` (`addPointWise` and `swiGLU`): the tuned config.
fn tune_point_wise(
    mut current_config: Params,
    untuned_config: &Params,
    env: &Env,
    out: &mut dyn Write,
    maybe_fp16_compile_options: &str,
) -> Result<Params, BackendError> {
    outln!(
        out,
        "------------------------------------------------------"
    );
    outln!(out, "Tuning pointWise (addPointWise + swiGLU)");

    let mi = env.model_info;
    let has_swiglu = mi.transformer_ffn_channels > 0;

    let mut configs = vec![current_config];
    if env.full {
        add_configs(
            &mut configs,
            |p, v| p.point_wise.ELTS_PER_THREAD = v,
            &[1, 2, 4, 8, 16, 32],
        );
        add_configs(
            &mut configs,
            |p, v| p.point_wise.LOCAL_SIZE = v,
            &[32, 64, 128, 256, 512],
        );
    } else {
        add_configs(
            &mut configs,
            |p, v| p.point_wise.ELTS_PER_THREAD = v,
            &[1, 2, 4, 8, 16],
        );
        add_configs(
            &mut configs,
            |p, v| p.point_wise.LOCAL_SIZE = v,
            &[32, 64, 128, 256],
        );
    }
    filter_configs(&mut configs, |p| p.point_wise.is_valid());
    shuffle_configs(&mut configs);
    configs.insert(0, current_config);

    let mut reference_config = current_config;
    reference_config.point_wise = untuned_config.point_wise;

    let num_channels = mi.trunk_num_channels;
    let ffn_channels = if has_swiglu {
        mi.transformer_ffn_channels
    } else {
        0
    };
    let padded_nn_xy_len = current_config.get_padded_nn_xy_len(
        env.nn_x_len,
        env.nn_y_len,
        current_config.can_use_fp16_tensor_cores_for_1x1,
    );
    let add_total_size = env.batch_size * num_channels * padded_nn_xy_len;
    let swiglu_total_size = if has_swiglu {
        env.batch_size * ffn_channels * padded_nn_xy_len
    } else {
        0
    };
    // Output: addPointWise results followed by swiGLU results (if applicable)
    let accum_input_vec = random_floats("tunePointWiseAccum", add_total_size);
    let value_input_vec = random_floats("tunePointWiseValue", add_total_size);
    let (swiglu_main_vec, swiglu_gate_vec) = if has_swiglu {
        (
            random_floats("tunePointWiseSwiGLUMain", swiglu_total_size),
            random_floats("tunePointWiseSwiGLUGate", swiglu_total_size),
        )
    } else {
        (Vec::new(), Vec::new())
    };

    let mut test = |cfg: &Params,
                    compute_on_cpu: bool|
     -> Result<(TuneAccums, Vec<f32>), BackendError> {
        let mut accums = TuneAccums::default();
        let num_to_record = 10;
        let mut ret = Vec::new();
        if compute_on_cpu {
            for _ in 0..num_to_record {
                // AddPointWise reference
                ret.extend(
                    accum_input_vec
                        .iter()
                        .zip(&value_input_vec)
                        .map(|(a, v)| a + v),
                );
                // SwiGLU reference
                ret.extend(
                    swiglu_main_vec
                        .iter()
                        .zip(&swiglu_gate_vec)
                        .map(|(&a, &b)| {
                            let silu_a = a / (1.0 + (-a).exp());
                            silu_a * b
                        }),
                );
            }
            return Ok((accums, ret));
        }

        let compile_options = cfg.point_wise.compile_options() + " " + maybe_fp16_compile_options;
        let (_add_program, add_kernel) = kernel_or_bad!(compile_kernel(
            env,
            "addPointWiseProgram",
            k::ADD_POINT_WISE,
            &compile_options,
            "addPointWise",
        ));
        let swiglu = if has_swiglu {
            Some(kernel_or_bad!(compile_kernel(
                env,
                "transformerSwiGLUProgram",
                k::TRANSFORMER_SWIGLU,
                &compile_options,
                "transformerSwiGLU",
            )))
        } else {
            None
        };

        let half = cfg.should_use_fp16_storage;
        let (value, _) =
            random_buffer(half, "tunePointWiseValue", env.context, add_total_size, 1.0)?;
        let make_accum_buf =
            || random_read_write_buffer(half, "tunePointWiseAccum", env.context, add_total_size);
        let swiglu_bufs = if has_swiglu {
            let (main, _) = random_buffer(
                half,
                "tunePointWiseSwiGLUMain",
                env.context,
                swiglu_total_size,
                1.0,
            )?;
            let (gate, _) = random_buffer(
                half,
                "tunePointWiseSwiGLUGate",
                env.context,
                swiglu_total_size,
                1.0,
            )?;
            let output = create_read_write_buffer_float_zeros(env.context, swiglu_total_size)?;
            Some((main, gate, output))
        } else {
            None
        };
        let mut accum = make_accum_buf()?;

        let reps = 20;
        for i in 0..reps {
            let weight = warmup_weight(i, num_to_record);
            // Run addPointWise
            let mut event = ptr::null_mut();
            let err = do_add_point_wise(
                add_kernel.0,
                env.queue,
                cfg,
                accum.0,
                value.0,
                add_total_size,
                Some(&mut event),
            );
            accums.count_result_and_free_event(err, event, weight)?;
            if accums.bad {
                break;
            }
            // Run swiGLU (if applicable)
            if let (Some((_, swiglu_kernel)), Some((main, gate, output))) = (&swiglu, &swiglu_bufs)
            {
                let mut event = ptr::null_mut();
                let err = do_swiglu(
                    swiglu_kernel.0,
                    env.queue,
                    cfg,
                    main.0,
                    gate.0,
                    output.0,
                    swiglu_total_size,
                    Some(&mut event),
                );
                accums.count_result_and_free_event(err, event, weight)?;
                if accums.bad {
                    break;
                }
            }
            if i < num_to_record {
                read_append(env.queue, &accum, add_total_size, half, &mut ret)?;
                if let Some((_, _, output)) = &swiglu_bufs {
                    read_append(env.queue, output, swiglu_total_size, half, &mut ret)?;
                }
            }
            // Re-upload accum for next rep since addPointWise modifies it in-place
            if i < reps - 1 {
                accum = make_accum_buf()?;
            }
        }
        Ok((accums, ret))
    };
    let judging = Judging {
        stop_on_reference_impl_fail: false,
        error_tolerance_scale: 0.05,
    };
    let best = test_all_configs(
        judging,
        &configs,
        &mut current_config,
        reference_config,
        out,
        env.verbose,
        |cfg| cfg.point_wise.desc(),
        &mut test,
    )?;
    if best.is_none() {
        return Err(BackendError(
            "Tuning pointWise failed - could not find any working configuration".to_owned(),
        ));
    }
    Ok(current_config)
}

/// KataGo `tuneAddChannelBiasesNCHW`: the tuned config.
fn tune_add_channel_biases_nchw(
    mut current_config: Params,
    untuned_config: &Params,
    env: &Env,
    out: &mut dyn Write,
    maybe_fp16_compile_options: &str,
) -> Result<Params, BackendError> {
    outln!(
        out,
        "------------------------------------------------------"
    );
    outln!(out, "Tuning addChannelBiasesNCHW");

    let mut configs = vec![current_config];
    // The same lists with `full` or not
    add_configs(
        &mut configs,
        |p, v| p.add_channel_biases_nchw.XY_ELTS_PER_THREAD = v,
        &[1, 2, 4],
    );
    add_configs(
        &mut configs,
        |p, v| p.add_channel_biases_nchw.NC_ELTS_PER_THREAD = v,
        &[1, 2, 4, 8],
    );
    filter_configs(&mut configs, |p| p.add_channel_biases_nchw.is_valid());
    shuffle_configs(&mut configs);
    configs.insert(0, current_config);

    let mut reference_config = current_config;
    reference_config.add_channel_biases_nchw = untuned_config.add_channel_biases_nchw;

    let num_channels = env.model_info.trunk_num_channels;
    let nn_xy_len = current_config.get_padded_nn_xy_len(
        env.nn_x_len,
        env.nn_y_len,
        current_config.can_use_fp16_tensor_cores_for_1x1,
    );
    let nc_size = env.batch_size * num_channels;
    let accum_size = nc_size * nn_xy_len;
    let output_num_floats = accum_size;
    let accum_input_vec = random_floats("tuneAddChannelBiasesAccum", accum_size);
    let bias_input_vec = random_floats("tuneAddChannelBiasesBias", nc_size);

    let mut test = |cfg: &Params,
                    compute_on_cpu: bool|
     -> Result<(TuneAccums, Vec<f32>), BackendError> {
        let mut accums = TuneAccums::default();
        let num_to_record = 10;
        let mut ret = Vec::new();
        if compute_on_cpu {
            for _ in 0..num_to_record {
                let rows = accum_input_vec.chunks(nn_xy_len as usize);
                for (row, bias) in rows.zip(&bias_input_vec) {
                    ret.extend(row.iter().map(|a| a + bias));
                }
            }
            return Ok((accums, ret));
        }
        let (_program, kernel) = kernel_or_bad!(compile_kernel(
            env,
            "addChannelBiasesNCHWProgram",
            k::ADD_CHANNEL_BIASES_NCHW,
            &(cfg.add_channel_biases_nchw.compile_options() + " " + maybe_fp16_compile_options),
            "addChannelBiasesNCHW",
        ));
        let half = cfg.should_use_fp16_storage;
        // accum needs to be read-write since the kernel modifies it in-place
        let make_accum_buf =
            || random_read_write_buffer(half, "tuneAddChannelBiasesAccum", env.context, accum_size);
        let mut accum = make_accum_buf()?;
        let bias = create_read_only_buffer(env.context, &mut bias_input_vec.clone())?;

        let reps = 20;
        for i in 0..reps {
            // Dispatch using same logic as openclbackend.cpp addChannelBiases
            let p = &cfg.add_channel_biases_nchw;
            let xy_threads = (nn_xy_len as usize).div_ceil(p.XY_ELTS_PER_THREAD as usize);
            let nc_threads = (nc_size as usize).div_ceil(p.NC_ELTS_PER_THREAD as usize);
            let global = [round_up_to_multiple(xy_threads, 32), nc_threads];
            let local = [32, 1];
            set_args!(kernel.0; accum, bias, nc_size, nn_xy_len);
            let mut event = ptr::null_mut();
            let err = enqueue(env.queue, kernel.0, &global, Some(&local), Some(&mut event));
            accums.count_result_and_free_event(err, event, warmup_weight(i, num_to_record))?;
            if accums.bad {
                break;
            }
            if i < num_to_record {
                read_append(env.queue, &accum, output_num_floats, half, &mut ret)?;
            }
            // Re-upload accum for next rep since kernel modifies it in-place
            if i < reps - 1 {
                accum = make_accum_buf()?;
            }
        }
        Ok((accums, ret))
    };
    let judging = Judging {
        stop_on_reference_impl_fail: false,
        error_tolerance_scale: 0.005,
    };
    let best = test_all_configs(
        judging,
        &configs,
        &mut current_config,
        reference_config,
        out,
        env.verbose,
        |cfg| cfg.add_channel_biases_nchw.desc(),
        &mut test,
    )?;
    if best.is_none() {
        return Err(BackendError(
            "Tuning addChannelBiasesNCHW failed - could not find any working configuration"
                .to_owned(),
        ));
    }
    Ok(current_config)
}

/// KataGo `tuneSpatialRMSNorm`: the tuned config.
fn tune_spatial_rms_norm(
    mut current_config: Params,
    untuned_config: &Params,
    env: &Env,
    out: &mut dyn Write,
    maybe_fp16_compile_options: &str,
) -> Result<Params, BackendError> {
    outln!(
        out,
        "------------------------------------------------------"
    );
    outln!(out, "Tuning spatialRMSNorm");

    let mut configs = vec![current_config];
    if env.full {
        add_configs(
            &mut configs,
            |p, v| p.spatial_rms_norm.TILE_SIZE = v,
            &[32, 64, 128, 256, 512, 1024],
        );
        add_configs(
            &mut configs,
            |p, v| p.spatial_rms_norm.APPLY_ELTS_PER_THREAD = v,
            &[1, 2, 4, 8, 16, 32],
        );
    } else {
        add_configs(
            &mut configs,
            |p, v| p.spatial_rms_norm.TILE_SIZE = v,
            &[32, 64, 128, 256, 512],
        );
        add_configs(
            &mut configs,
            |p, v| p.spatial_rms_norm.APPLY_ELTS_PER_THREAD = v,
            &[1, 2, 4, 8, 16],
        );
    }
    filter_configs(&mut configs, |p| p.spatial_rms_norm.is_valid());
    shuffle_configs(&mut configs);
    configs.insert(0, current_config);

    let mut reference_config = current_config;
    reference_config.spatial_rms_norm = untuned_config.spatial_rms_norm;

    let num_channels = env.model_info.trunk_num_channels;
    let padded_nn_xy_len = current_config.get_padded_nn_xy_len(
        env.nn_x_len,
        env.nn_y_len,
        current_config.can_use_fp16_tensor_cores_for_1x1,
    );
    let input_num_floats = env.batch_size * num_channels * padded_nn_xy_len;
    let output_num_floats = input_num_floats;
    let input_vec = random_floats("tuneSpatialRMSNormInput", input_num_floats);
    let gamma_vec = random_floats("tuneSpatialRMSNormGamma", num_channels);
    let beta_vec = random_floats("tuneSpatialRMSNormBeta", num_channels);

    let mut test =
        |cfg: &Params, compute_on_cpu: bool| -> Result<(TuneAccums, Vec<f32>), BackendError> {
            let accums = TuneAccums::default();
            let xy_size = padded_nn_xy_len;
            let mask_sum_val = xy_size as f32;
            if compute_on_cpu {
                let one = cpu_spatial_rms_norm(
                    &input_vec,
                    &gamma_vec,
                    &beta_vec,
                    env.batch_size,
                    num_channels,
                    xy_size,
                    mask_sum_val,
                );
                return Ok((accums, one.repeat(10)));
            }
            test_spatial_rms_norm(
                env,
                cfg,
                maybe_fp16_compile_options,
                (num_channels, xy_size),
                &gamma_vec,
                &beta_vec,
                output_num_floats,
            )
        };
    let judging = Judging {
        stop_on_reference_impl_fail: false,
        error_tolerance_scale: 0.05,
    };
    let best = test_all_configs(
        judging,
        &configs,
        &mut current_config,
        reference_config,
        out,
        env.verbose,
        |cfg| cfg.spatial_rms_norm.desc(),
        &mut test,
    )?;
    if best.is_none() {
        return Err(BackendError(
            "Tuning spatialRMSNorm failed - could not find any working configuration".to_owned(),
        ));
    }
    Ok(current_config)
}

/// The CPU reference of `tuneSpatialRMSNorm`, for one repetition.
fn cpu_spatial_rms_norm(
    input_vec: &[f32],
    gamma_vec: &[f32],
    beta_vec: &[f32],
    batch_size: i32,
    num_channels: i32,
    xy_size: i32,
    mask_sum_val: f32,
) -> Vec<f32> {
    let (num_channels, xy_size) = (num_channels as usize, xy_size as usize);
    let mut out = vec![0.0; batch_size as usize * num_channels * xy_size];
    for n in 0..batch_size as usize {
        // Compute sum of squares across all channels and spatial positions
        let mut sum_sq = 0.0f32;
        for c in 0..num_channels {
            for xy in 0..xy_size {
                let val = input_vec[(n * num_channels + c) * xy_size + xy]; // mask is 1.0
                sum_sq += val * val;
            }
        }
        let denom = mask_sum_val * num_channels as f32;
        let rms = 1.0 / (sum_sq / denom + 1e-6).sqrt();
        // Apply normalization
        for c in 0..num_channels {
            for xy in 0..xy_size {
                let i = (n * num_channels + c) * xy_size + xy;
                out[i] = input_vec[i] * rms * gamma_vec[c] + beta_vec[c]; // mask is 1.0
            }
        }
    }
    out
}

/// The GPU test of `tuneSpatialRMSNorm`: its three kernels, timing the last.
fn test_spatial_rms_norm(
    env: &Env,
    cfg: &Params,
    maybe_fp16_compile_options: &str,
    (num_channels, xy_size): (i32, i32),
    gamma_vec: &[f32],
    beta_vec: &[f32],
    output_num_floats: i32,
) -> Result<(TuneAccums, Vec<f32>), BackendError> {
    let mut accums = TuneAccums::default();
    let reduce_options = cfg.spatial_rms_norm.reduce_compile_options();
    let (_sum_sq_program, sum_sq_kernel) = kernel_or_bad!(compile_kernel(
        env,
        "transformerSpatialRMSNormSumSqProgram",
        k::TRANSFORMER_SPATIAL_RMS_NORM_SUM_SQ,
        &(reduce_options.clone() + " " + maybe_fp16_compile_options),
        "transformerSpatialRMSNormSumSq",
    ));
    let (_reduce_program, reduce_kernel) = kernel_or_bad!(compile_kernel(
        env,
        "transformerSpatialRMSNormReduceProgram",
        k::TRANSFORMER_SPATIAL_RMS_NORM_REDUCE,
        &reduce_options,
        "transformerSpatialRMSNormReduce",
    ));
    let (_apply_program, apply_kernel) = kernel_or_bad!(compile_kernel(
        env,
        "transformerSpatialRMSNormApplyProgram",
        k::TRANSFORMER_SPATIAL_RMS_NORM_APPLY,
        &(cfg.spatial_rms_norm.apply_compile_options() + " " + maybe_fp16_compile_options),
        "transformerSpatialRMSNormApply",
    ));

    let tile_size = cfg.spatial_rms_norm.TILE_SIZE;
    let sizing = compute_spatial_rms_norm_sizing(tile_size, num_channels * xy_size);

    let half = cfg.should_use_fp16_storage;
    let batch_size = env.batch_size;
    let input_num_floats = batch_size * num_channels * xy_size;
    let (input, _) = random_buffer(
        half,
        "tuneSpatialRMSNormInput",
        env.context,
        input_num_floats,
        1.0,
    )?;
    let mask = if half {
        constant_read_only_buffer_half(env.context, batch_size * xy_size, 1.0)?
    } else {
        constant_read_only_buffer_float(env.context, batch_size * xy_size, 1.0)?
    };
    let mask_sum = constant_read_only_buffer_float(env.context, batch_size, xy_size as f32)?;
    let gamma = create_read_only_buffer(env.context, &mut gamma_vec.to_vec())?;
    let beta = create_read_only_buffer(env.context, &mut beta_vec.to_vec())?;
    let partial_sums_buf =
        create_read_write_buffer_float_zeros(env.context, batch_size * sizing.num_chw_workgroups)?;
    let final_sum_buf = create_read_write_buffer_float_zeros(env.context, batch_size)?;
    let output = create_read_write_buffer_float_zeros(env.context, output_num_floats)?;

    let reps = 20;
    let num_to_record = 10;
    let mut ret = Vec::new();
    for i in 0..reps {
        // Kernel 1: SumSq (pass 1 reduction)
        let err = do_spatial_rms_norm_sum_sq(
            sum_sq_kernel.0,
            env.queue,
            batch_size,
            num_channels,
            xy_size,
            tile_size,
            sizing.tiles_per_group_pass1,
            sizing.num_chw_workgroups,
            input.0,
            mask.0,
            partial_sums_buf.0,
            None,
        );
        if err != 0 {
            accums.fail(err);
            break;
        }
        // Kernel 2: Reduce (pass 2 reduction)
        let err = do_spatial_rms_norm_reduce(
            reduce_kernel.0,
            env.queue,
            batch_size,
            sizing.num_chw_workgroups,
            tile_size,
            sizing.tiles_per_group_pass2,
            partial_sums_buf.0,
            final_sum_buf.0,
            None,
        );
        if err != 0 {
            accums.fail(err);
            break;
        }
        // Kernel 3: Apply
        let tuner_epsilon = 1e-6f32;
        let mut event = ptr::null_mut();
        let err = do_spatial_rms_norm_apply(
            apply_kernel.0,
            env.queue,
            cfg,
            batch_size,
            num_channels,
            xy_size,
            tuner_epsilon,
            input.0,
            output.0,
            gamma.0,
            beta.0,
            mask.0,
            mask_sum.0,
            final_sum_buf.0,
            Some(&mut event),
        );
        accums.count_result_and_free_event(err, event, warmup_weight(i, num_to_record))?;
        if accums.bad {
            break;
        }
        if i < num_to_record {
            read_append(env.queue, &output, output_num_floats, half, &mut ret)?;
        }
    }
    Ok((accums, ret))
}

// ---------------------------------------------------------------------------------------------
// The thread that keeps the GPU busy

/// KataGo `dummyThreadLoop`: keeps the GPU busy while tuning, so that GPUs with dynamic clock
/// speeds stay at a high setting. `initialized_or_dead` is sent to (or dropped) once the
/// kernels are ready (or failed); the loop runs until `should_stop`.
fn dummy_thread_loop(
    all_device_infos: &[DeviceInfo],
    gpu_idx_for_tuning: i32,
    initialized_or_dead: mpsc::Sender<()>,
    should_stop: &AtomicBool,
    log: &LogSink,
) {
    if let Err(message) = dummy_thread_body(
        all_device_infos,
        gpu_idx_for_tuning,
        initialized_or_dead,
        should_stop,
        log,
    ) {
        // If we can't compile the kernel for the dummy thread, then just quit.
        log("WARNING: Dummy thread to load the GPU while tuning failed");
        log(&message);
    }
}

fn dummy_thread_body(
    all_device_infos: &[DeviceInfo],
    gpu_idx_for_tuning: i32,
    initialized_or_dead: mpsc::Sender<()>,
    should_stop: &AtomicBool,
    log: &LogSink,
) -> Result<(), String> {
    let enable_profiling = false;
    let devices_context = DevicesContext::new(
        all_device_infos,
        &[gpu_idx_for_tuning],
        &mut |line| log(&line),
        enable_profiling,
    )
    .map_err(|e| e.0)?;
    let device = devices_context
        .find_gpu_exn(gpu_idx_for_tuning)
        .map_err(|e| e.0)?;
    let context = device.context;
    let queue = device.command_queue;
    let devices = [device.info.device_id];

    let mut cfg = Params::default();
    cfg.x_gemm_direct.MDIMCD = 8;
    cfg.x_gemm_direct.NDIMCD = 8;
    cfg.x_gemm_direct.MDIMAD = 8;
    cfg.x_gemm_direct.NDIMBD = 8;

    let compile = |name, source, options: &str| {
        try_compile_program(name, context, &devices, source, options)
            .map_err(|e| e.0)?
            .map_err(|e| format!("Compile error: {e}"))
    };
    let xgemm_program = compile(
        "xgemmDirectProgram",
        k::XGEMM_DIRECT,
        &(cfg.x_gemm_direct.compile_options() + " -DROUTINE_GEMMSTRIDEDBATCHED"),
    )?;
    let add_point_wise_program = compile("addPointWiseProgram", k::ADD_POINT_WISE, "")?;
    let kernel = |program: &Program, name: &str| {
        Kernel::try_new(program, name).map_err(|err| format!("createKernel error code {err}"))
    };
    let xgemm_kernel = kernel(&xgemm_program, "XgemmDirectStridedBatchedNN")?;
    let add_point_wise_kernel = kernel(&add_point_wise_program, "addPointWise")?;

    let batch_size = 1;
    let m_size = 97;
    let k_size = 151;
    let random = |seed, n, scale| {
        random_read_only_buffer_float(seed, context, n, scale)
            .map(|(mem, _)| mem)
            .map_err(|e| e.0)
    };
    let scale = 1.2 / f64::from(k_size);
    let matrix_a = random("dummyThreadA", k_size * k_size, scale)?;
    let matrix_b = random("dummyThreadB", k_size * k_size, scale)?;
    let matrix_c = random("dummyThreadC", m_size * k_size, 1.0)?;
    let matrix_d = random("dummyThreadD", m_size * k_size, 1.0)?;
    let zeros = || create_read_write_buffer_float_zeros(context, m_size * k_size).map_err(|e| e.0);
    let mut buffer = zeros()?;
    let mut buffer2 = zeros()?;
    let mut output = vec![0.0f32; (m_size * k_size) as usize];

    // Batch size 1, so no strides
    let (a_stride, b_stride, c_stride) = (0, 0, 0);

    let mut rand = Rand::from_seed("dummyThreadLoop");
    let _ = initialized_or_dead.send(());
    drop(initialized_or_dead);

    let wait = |err: ClInt, event: ClEvent, what: &str| -> Result<(), String> {
        if err != 0 {
            return Err(format!("{what} error code {err}"));
        }
        // SAFETY: the event was returned by the enqueue that succeeded.
        let err = unsafe { (cl().clWaitForEvents)(1, &raw const event) };
        // If the kernel does bad things the error might also pop up here
        if err != 0 {
            return Err(format!("{what} error code {err}"));
        }
        // SAFETY: the event is released once.
        unsafe { (cl().clReleaseEvent)(event) };
        Ok(())
    };

    let mut total = 0.0f64;
    let mut first = true;
    while !should_stop.load(Ordering::Relaxed) {
        // KataGo `rand.nextInt(0,6)`
        let mut which = rand.next_u32_below(7);
        if first {
            which = 4;
            first = false;
        }
        match which {
            0..=3 => {
                let mut event = ptr::null_mut();
                let err = do_strided_batched_xgemm_direct_km_kn_nm(
                    xgemm_kernel.0,
                    queue,
                    &cfg,
                    m_size,
                    k_size,
                    k_size,
                    a_stride,
                    b_stride,
                    c_stride,
                    buffer.0,
                    if which <= 1 { matrix_a.0 } else { matrix_b.0 },
                    buffer2.0,
                    batch_size,
                    Some(&mut event),
                );
                wait(err, event, "doStridedBatchedXGemmDirect_KM_KN_NM")?;
                std::mem::swap(&mut buffer, &mut buffer2);
            }
            4 | 5 => {
                let mut event = ptr::null_mut();
                let default_params = Params::default();
                let err = do_add_point_wise(
                    add_point_wise_kernel.0,
                    queue,
                    &default_params,
                    buffer.0,
                    if which == 4 { matrix_c.0 } else { matrix_d.0 },
                    m_size * k_size,
                    Some(&mut event),
                );
                wait(err, event, "doStridedBatchedXGemmDirect_KM_KN_NM")?;
            }
            _ => {
                blocking_read_buffer(queue, buffer.0, &mut output).map_err(|e| e.0)?;
                let sub_total: f32 = output.iter().sum();
                total += f64::from(sub_total);
            }
        }
    }
    let _ = total;
    Ok(())
}

// ---------------------------------------------------------------------------------------------
// The tuning

/// KataGo's `testFP16Mode`, `testFP16StorageMode`, `testFP16ComputeMode` and
/// `testFP16TensorCoresMode`: `None` is `auto`.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TestFp16Modes {
    pub fp16: Enabled,
    pub storage: Enabled,
    pub compute: Enabled,
    pub tensor_cores: Enabled,
}

impl TestFp16Modes {
    /// All `auto`, as KataGo always tunes (`createComputeContext`).
    pub(crate) const AUTO: Self = Self {
        fp16: None,
        storage: None,
        compute: None,
        tensor_cores: None,
    };
}

/// What [`tune`] tunes for, KataGo `OpenCLTuner::tune`'s arguments.
#[derive(Debug, Clone, Copy)]
pub(crate) struct TuneRequest<'a> {
    pub gpu_idx: i32,
    pub batch_size: i32,
    pub nn_x_len: i32,
    pub nn_y_len: i32,
    pub test_fp16: TestFp16Modes,
    pub model_info: &'a ModelInfoForTuning,
    pub full: bool,
    pub winograd_3x3_tile_size: i32,
    pub verbose: Verbosity,
}

/// KataGo `OpenCLTuner::tune`: the tuned config, starting from `initial_config`, with the
/// device's queue in `devices_context`, which must have profiling enabled. Its progress goes to
/// `out`, and what the thread beside it logs to `log`.
pub(crate) fn tune(
    initial_config: &Params,
    all_device_infos: &[DeviceInfo],
    devices_context: &DevicesContext,
    req: &TuneRequest,
    out: &mut dyn Write,
    log: &LogSink,
) -> Result<Params, BackendError> {
    let device = devices_context.find_gpu_exn(req.gpu_idx)?;
    let devices = [device.info.device_id];
    let env = Env {
        context: device.context,
        queue: device.command_queue,
        devices: &devices,
        batch_size: req.batch_size,
        nn_x_len: req.nn_x_len,
        nn_y_len: req.nn_y_len,
        model_info: req.model_info,
        full: req.full,
        verbose: req.verbose,
    };
    outln!(
        out,
        "Beginning GPU tuning for {} modelVersion {} channels {}",
        device.info.name,
        req.model_info.model_version,
        req.model_info.trunk_num_channels
    );

    // Start a dummy thread to put a bunch of load on the GPU, so that we can encourage
    // dynamic-clock-speed GPUs to stay at a high setting during the tuning.
    let should_stop = AtomicBool::new(false);
    std::thread::scope(|scope| {
        let (initialized_or_dead, wait_initialized) = mpsc::channel();
        let gpu_idx = device.info.gpu_idx;
        let stop = &should_stop;
        let dummy = scope.spawn(move || {
            dummy_thread_loop(all_device_infos, gpu_idx, initialized_or_dead, stop, log);
        });
        // Either the kernels are ready, or the thread failed and dropped its sender.
        let _ = wait_initialized.recv();
        // Stops the thread however the tuning ends, so that the scope does not wait for ever.
        let stopper = StopOnDrop(&should_stop);
        let result = tune_all(initial_config, &env, req, &device.info, out);
        drop(stopper);
        // Joined here so that a panic of the dummy thread does not spoil the tuning.
        let _ = dummy.join();
        result
    })
}

/// Tells the dummy thread to stop when dropped. KataGo 1.19.0 `DummyThreadStopper`.
struct StopOnDrop<'a>(&'a AtomicBool);

impl Drop for StopOnDrop<'_> {
    fn drop(&mut self) {
        self.0.store(true, Ordering::Relaxed);
    }
}

/// The body of KataGo `OpenCLTuner::tune`, while the dummy thread runs.
fn tune_all(
    initial_config: &Params,
    env: &Env,
    req: &TuneRequest,
    device: &DeviceInfo,
    out: &mut dyn Write,
) -> Result<Params, BackendError> {
    let mut untuned_config = Params::default();
    let mut current_config = *initial_config;
    let tile = match req.winograd_3x3_tile_size {
        2 => Some((4, 2)),
        4 => Some((6, 4)),
        _ => None,
    };
    if let Some((in_tile, out_tile)) = tile {
        outln!(
            out,
            "Setting winograd3x3TileSize = {}",
            req.winograd_3x3_tile_size
        );
        for cfg in [&mut untuned_config, &mut current_config] {
            cfg.conv3x3.INTILE_XSIZE = in_tile;
            cfg.conv3x3.INTILE_YSIZE = in_tile;
            cfg.conv3x3.OUTTILE_XSIZE = out_tile;
            cfg.conv3x3.OUTTILE_YSIZE = out_tile;
        }
    }
    if !current_config.is_valid() {
        outln!(
            out,
            "Loaded a config but the config was invalid, starting tuning from basic config"
        );
        current_config = untuned_config;
    }

    let (result, best_xgemm_direct_kernels_per_second) =
        tune_xgemm_direct(current_config, &untuned_config, env, out)?;
    current_config = result;

    current_config = tune_fp16(
        current_config,
        &untuned_config,
        env,
        out,
        req.test_fp16,
        device,
        best_xgemm_direct_kernels_per_second,
    )?;

    outln!(
        out,
        "------------------------------------------------------"
    );
    let mut maybe_fp16_compile_options = String::new();
    if current_config.should_use_fp16_storage {
        outln!(out, "Using FP16 storage!");
        maybe_fp16_compile_options += FP16_STORAGE_DEFINE;
    } else {
        outln!(out, "Using FP32 storage!");
    }
    if current_config.should_use_fp16_compute {
        outln!(out, "Using FP16 compute!");
        maybe_fp16_compile_options += FP16_COMPUTE_DEFINE;
    } else {
        outln!(out, "Using FP32 compute!");
    }
    if current_config.should_use_fp16_tensor_cores {
        outln!(out, "Using FP16 tensor cores!");
    }
    let opts = maybe_fp16_compile_options.as_str();

    current_config = tune_transform(current_config, &untuned_config, env, out, opts, false)?;
    current_config = tune_transform(current_config, &untuned_config, env, out, opts, true)?;
    current_config = tune_gpool(current_config, &untuned_config, env, out, opts)?;
    current_config = tune_transformer_attention(current_config, &untuned_config, env, out, opts)?;
    current_config = tune_transformer_rms_norm(current_config, &untuned_config, env, out, opts)?;
    current_config = tune_point_wise(current_config, &untuned_config, env, out, opts)?;
    current_config = tune_add_channel_biases_nchw(current_config, &untuned_config, env, out, opts)?;
    current_config = tune_spatial_rms_norm(current_config, &untuned_config, env, out, opts)?;

    // Copy 5x5 conv parameters over from 3x3 conv parameters
    // Don't spend the time to separately tune, just assume they're reasonable
    current_config.conv5x5.trans_local_size0 = current_config.conv3x3.trans_local_size0;
    current_config.conv5x5.trans_local_size1 = current_config.conv3x3.trans_local_size1;
    current_config.conv5x5.untrans_local_size0 = current_config.conv3x3.untrans_local_size0;
    current_config.conv5x5.untrans_local_size1 = current_config.conv3x3.untrans_local_size1;
    current_config.conv5x5.untrans_local_size2 = current_config.conv3x3.untrans_local_size2;

    outln!(out, "Done tuning");
    outln!(
        out,
        "------------------------------------------------------"
    );
    Ok(current_config)
}

/// Since FP16 loses precision, require that it be faster by at least this much to use it.
/// KataGo `FP16_REQUIRED_SPEEDUP`.
const FP16_REQUIRED_SPEEDUP: f64 = 1.2;
/// Tensor cores actually sometimes seem to perform better in practice than the tuning
/// indicates. KataGo `FP16_TENSORCORE_REQUIRED_SPEEDUP`.
const FP16_TENSORCORE_REQUIRED_SPEEDUP: f64 = 0.9;

/// Whether to tune the tensor core kernels, which are NVIDIA PTX inline assembly: no other
/// vendor's compiler can build them, and some crash the whole process on them instead of
/// reporting a build failure. KataGo 1.19.0 `shouldTestFP16TensorCores`.
fn should_test_fp16_tensor_cores(mode: Enabled, is_nvidia: bool) -> bool {
    mode.unwrap_or(is_nvidia)
}

/// The part of KataGo `OpenCLTuner::tune` that tunes `xGemm` and decides whether to use FP16:
/// storage, compute and tensor cores.
fn tune_fp16(
    current_config: Params,
    untuned_config: &Params,
    env: &Env,
    out: &mut dyn Write,
    modes: TestFp16Modes,
    device: &DeviceInfo,
    best_xgemm_direct_kernels_per_second: f64,
) -> Result<Params, BackendError> {
    let (best, result) = tune_xgemm(
        current_config,
        untuned_config,
        env,
        out,
        WinogradGemm::XGemm {
            fp16_storage: false,
        },
    )?;
    let mut best_kernels_per_second = best.unwrap_or(0.0);
    let mut current_config = result;

    // Start with having nothing enabled by default
    current_config.can_use_fp16_storage = false;
    current_config.can_use_fp16_compute = false;
    current_config.can_use_fp16_tensor_cores = false;
    current_config.can_use_fp16_tensor_cores_for_1x1 = false;
    current_config.should_use_fp16_storage = false;
    current_config.should_use_fp16_compute = false;
    current_config.should_use_fp16_tensor_cores = false;
    current_config.should_use_fp16_tensor_cores_for_1x1 = false;
    // Initialize xGemm16 config to the best non-fp16 config, by default
    current_config.x_gemm16 = current_config.x_gemm;

    let should_test_fp16 = modes.fp16 != Some(false);
    // Try FP16 if allowed
    if !should_test_fp16 {
        outln!(out, "Not enabling FP16 for anything since FP16 disabled");
        return Ok(current_config);
    }
    let best_kernels_per_second_fp32_only = best_kernels_per_second;
    let mut found_good_fp16 = false;

    if modes.tensor_cores.is_none() && !device.is_nvidia {
        outln!(
            out,
            "Skipping FP16 tensor core tuning since this is not an NVIDIA device"
        );
    }
    if should_test_fp16_tensor_cores(modes.tensor_cores, device.is_nvidia) {
        match tune_hgemm_wmma(current_config, untuned_config, env, out)? {
            (None, _) => {
                outln!(
                    out,
                    "FP16 tensor core tuning failed, assuming no FP16 tensor core support"
                );
            }
            (Some(best16), result16)
                if best16 / FP16_TENSORCORE_REQUIRED_SPEEDUP < best_kernels_per_second =>
            {
                current_config = result16;
                current_config.can_use_fp16_storage = true;
                current_config.can_use_fp16_tensor_cores = true;
                outln!(
                    out,
                    "FP16 tensor cores not significantly faster, not enabling"
                );
            }
            (Some(best16), result16) => {
                current_config = result16;
                current_config.can_use_fp16_storage = true;
                current_config.can_use_fp16_tensor_cores = true;
                current_config.should_use_fp16_storage = true;
                current_config.should_use_fp16_tensor_cores = true;
                best_kernels_per_second = best16 / FP16_TENSORCORE_REQUIRED_SPEEDUP;
                found_good_fp16 = true;
                outln!(out, "Enabling FP16 tensor cores due to better performance");
            }
        }
        // Also try tuning FP16 tensor cores for 1x1 convs
        match tune_hgemm_wmma_nchw(current_config, untuned_config, env, out)? {
            (None, _) => {
                outln!(out, "FP16 tensor core tuning failed for 1x1 convs");
                current_config.can_use_fp16_tensor_cores_for_1x1 = false;
                current_config.should_use_fp16_tensor_cores_for_1x1 = false;
            }
            // If we're using tensor cores normally, AND they're fast enough, then use them for
            // 1x1 convs. Require a 20% speedup to be conservative: this pads every spatial plane,
            // so all other spatial kernels also run on the padded length, a cost that this
            // GEMM-only timing does not include.
            (Some(best16), result16)
                if current_config.should_use_fp16_tensor_cores
                    && best16 / 1.2 >= best_xgemm_direct_kernels_per_second =>
            {
                outln!(out, "FP16 tensor cores enabled for 1x1 convs");
                current_config = result16;
                current_config.can_use_fp16_tensor_cores_for_1x1 = true;
                current_config.should_use_fp16_tensor_cores_for_1x1 = true;
            }
            (Some(_), result16) => {
                outln!(out, "FP16 tensor cores not enabled for 1x1 convs");
                current_config = result16;
                current_config.can_use_fp16_tensor_cores_for_1x1 = true;
                current_config.should_use_fp16_tensor_cores_for_1x1 = false;
            }
        }
    }

    let should_test_fp16_compute =
        modes.compute == Some(true) || (modes.compute.is_none() && device.supports_fp16_compute);
    if should_test_fp16_compute {
        match tune_xgemm(
            current_config,
            untuned_config,
            env,
            out,
            WinogradGemm::XGemm16,
        )? {
            (None, _) => {
                outln!(
                    out,
                    "FP16 compute tuning failed, assuming no FP16 compute support"
                );
                current_config.x_gemm16 = current_config.x_gemm;
            }
            (Some(best16), result16)
                if best16 / FP16_REQUIRED_SPEEDUP < best_kernels_per_second_fp32_only =>
            {
                current_config = result16;
                current_config.can_use_fp16_compute = true;
                outln!(out, "FP16 compute not significantly faster, not enabling");
            }
            (Some(best16), result16)
                if best16 / FP16_REQUIRED_SPEEDUP < best_kernels_per_second =>
            {
                current_config = result16;
                current_config.can_use_fp16_compute = true;
                current_config.should_use_fp16_compute = true;
                outln!(
                    out,
                    "FP16 compute not significantly faster than tensor cores, using it generally but using tensor cores for convs"
                );
            }
            (Some(best16), result16) => {
                current_config = result16;
                current_config.can_use_fp16_compute = true;
                current_config.can_use_fp16_storage = true;
                current_config.should_use_fp16_storage = true;
                current_config.should_use_fp16_compute = true;
                current_config.should_use_fp16_tensor_cores = false;
                current_config.should_use_fp16_tensor_cores_for_1x1 = false;
                best_kernels_per_second = best16 / FP16_REQUIRED_SPEEDUP;
                found_good_fp16 = true;
                outln!(out, "Enabling FP16 compute due to better performance");
            }
        }
    }

    let should_test_fp16_storage =
        modes.storage == Some(true) || (modes.storage.is_none() && !found_good_fp16);
    if should_test_fp16_storage {
        match tune_xgemm(
            current_config,
            untuned_config,
            env,
            out,
            WinogradGemm::XGemm { fp16_storage: true },
        )? {
            (None, _) => {
                outln!(
                    out,
                    "FP16 storage tuning failed, assuming no FP16 storage support"
                );
            }
            (Some(best16), _) if best16 / FP16_REQUIRED_SPEEDUP < best_kernels_per_second => {
                current_config.can_use_fp16_storage = true;
                outln!(
                    out,
                    "FP16 storage not significantly faster, not enabling on its own"
                );
            }
            (Some(_), result16) => {
                current_config = result16;
                current_config.can_use_fp16_storage = true;
                current_config.should_use_fp16_storage = true;
                current_config.should_use_fp16_compute = false;
                current_config.should_use_fp16_tensor_cores = false;
                current_config.should_use_fp16_tensor_cores_for_1x1 = false;
                outln!(out, "Enabling FP16 storage due to better performance");
            }
        }
    }
    Ok(current_config)
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn the_dummy_thread_stops_when_the_tuning_panics() {
        let stop = AtomicBool::new(false);
        let tuning = std::panic::AssertUnwindSafe(|| {
            let _stopper = StopOnDrop(&stop);
            std::panic::resume_unwind(Box::new("tuning"));
        });
        assert!(std::panic::catch_unwind(tuning).is_err());
        assert!(stop.load(Ordering::Relaxed));
    }

    #[test]
    fn tensor_cores_are_tuned_on_nvidia_devices_or_when_asked() {
        assert!(should_test_fp16_tensor_cores(None, true));
        assert!(!should_test_fp16_tensor_cores(None, false));
        assert!(should_test_fp16_tensor_cores(Some(true), false));
        assert!(!should_test_fp16_tensor_cores(Some(false), true));
    }

    #[test]
    fn fmt_g_writes_as_cpp_streams() {
        let got: Vec<String> = [
            0.0,
            1.0,
            1234.5678,
            123_456.0,
            1_234_567.0,
            0.000_123_4,
            1e-5,
            2.5e-7,
        ]
        .iter()
        .map(|&x| fmt_g(x))
        .collect();
        assert_eq!(
            got,
            [
                "0",
                "1",
                "1234.57",
                "123456",
                "1.23457e+06",
                "0.0001234",
                "1e-05",
                "2.5e-07"
            ]
        );
    }

    #[test]
    fn cpu_attention_with_zero_queries_averages_values() {
        // Two heads sharing one KV head; Q = 0 makes every score 0, so each output is the mean
        // of V over the positions.
        let (heads, kv_heads, head_dim, v_head_dim, seq) = (2, 1, 2, 2, 3);
        let q = vec![0.0f32; (heads * head_dim * seq) as usize];
        let k = vec![0.5f32; (kv_heads * head_dim * seq) as usize];
        let v = vec![1.0, 2.0, 6.0, -3.0, 0.0, 3.0];
        let mut out = vec![0.0f32; (heads * v_head_dim * seq) as usize];
        cpu_attention(
            &q, &k, &v, &mut out, 1, heads, kv_heads, head_dim, v_head_dim, seq, 0.5,
        );
        for h in 0..2 {
            for pos in 0..3 {
                assert!((out[(h * 2) * 3 + pos] - 3.0).abs() < 1e-6);
                assert!(out[(h * 2 + 1) * 3 + pos].abs() < 1e-6);
            }
        }
    }

    #[test]
    fn cpu_attention_follows_the_largest_score() {
        // One head, two positions: a large score on position 1 picks its value.
        let q = vec![10.0f32, 10.0];
        let k = vec![-10.0f32, 10.0];
        let v = vec![-1.0f32, 4.0];
        let mut out = vec![0.0f32; 2];
        cpu_attention(&q, &k, &v, &mut out, 1, 1, 1, 1, 1, 2, 1.0);
        assert!(out.iter().all(|&o| (o - 4.0).abs() < 1e-6));
    }

    #[test]
    fn cpu_transformer_rms_norm_scales_each_position() {
        // Two channels, two positions: position 0 is (3, 4), rms 1/sqrt(12.5 + 1e-6).
        let input = vec![3.0f32, 1.0, 4.0, 1.0];
        let weight = vec![1.0f32, 2.0];
        let out = cpu_transformer_rms_norm(&input, &weight, 1, 2, 2);
        let r0 = 1.0 / (12.5f32 + 1e-6).sqrt();
        let r1 = 1.0 / (1.0f32 + 1e-6).sqrt();
        let want = [3.0 * r0, 1.0 * r1, 4.0 * r0 * 2.0, 1.0 * r1 * 2.0];
        for (o, w) in out.iter().zip(want) {
            assert!((o - w).abs() < 1e-6, "{o} {w}");
        }
    }

    #[test]
    fn half_cast_rounds_once() {
        // Just above the tie between 1 and 1 + 2^-10, but a tie once rounded to f32.
        let d = 1.0 + 2f64.powi(-11) + 2f64.powi(-40);
        assert_eq!(half_cast(d).to_f64(), 1.0 + 2f64.powi(-10));
        // A real tie goes to the even half.
        assert_eq!(half_cast(1.0 + 2f64.powi(-11)).to_f64(), 1.0);
        assert_eq!(half_cast(-0.25).to_f64(), -0.25);
        assert_eq!(half_cast(0.0).to_f64(), 0.0);
        assert_eq!(half_cast(1e9), f16::INFINITY);
    }

    #[test]
    fn add_configs_puts_values_outermost() {
        let mut configs = vec![Params::default(); 2];
        configs[1].g_pool.XYSTRIDE = 7;
        add_configs(&mut configs, |p, v| p.g_pool.BATCHSTRIDE = v, &[1, 2]);
        let got: Vec<(i32, i32)> = configs
            .iter()
            .map(|p| (p.g_pool.BATCHSTRIDE, p.g_pool.XYSTRIDE))
            .collect();
        let default_xy = Params::default().g_pool.XYSTRIDE;
        assert_eq!(got, [(1, default_xy), (1, 7), (2, default_xy), (2, 7)]);
    }

    #[test]
    fn dedup_keeps_the_first_of_each() {
        let a = Params::default();
        let mut b = a;
        b.g_pool.XYSTRIDE = 7;
        let mut configs = vec![a, b, a, b];
        dedup_configs_stable(&mut configs);
        assert_eq!(configs, [a, b]);
    }

    #[test]
    fn error_penalty_is_katagos() {
        // No error: no penalty.
        assert_eq!(error_penalty_factor(0.0, 0.01), 1.0);
        // Beyond the threshold (min(0.5, 5 * scale)): zero.
        assert_eq!(error_prop(&[1.0], &[2.0], 0.01), 1.0);
        assert_eq!(error_penalty_factor(1.0, 0.01), 0.0);
        // In between: 0.9 * (1 - sqrt(e / (e + scale))).
        let e = 0.01;
        let want = 0.9 * (1.0 - (e / (e + 0.01f64)).sqrt());
        assert!((error_penalty_factor(e, 0.01) - want).abs() < 1e-12);
        // Different lengths and non-finite values are the largest error.
        assert_eq!(error_prop(&[1.0], &[1.0, 2.0], 0.01), 1.0);
        assert_eq!(error_prop(&[1.0], &[f32::NAN], 0.01), 1.0);
    }

    #[test]
    fn cpu_batched_mat_mul_multiplies() {
        // m=2, n=3, k=2 with A[m + k*m], B[n + k*n], C[m + n*m].
        let a = [1.0, 2.0, 3.0, 4.0];
        let b = [1.0, 0.0, 2.0, 0.0, 1.0, 1.0];
        let mut c = [0.0; 6];
        cpu_batched_mat_mul(&a, &b, &mut c, 1, 2, 3, 2, 0, 0, 0);
        // C[m][n] = sum_k A[m][k] B[k][n]
        assert_eq!(c, [1.0, 2.0, 3.0, 4.0, 5.0, 8.0]);
    }

    #[test]
    fn gemm_cases_follow_the_model() {
        let info = ModelInfoForTuning {
            max_conv_channels_1x1: 128,
            max_conv_channels_3x3: 160,
            trunk_num_channels: 128,
            mid_num_channels: 128,
            regular_num_channels: 96,
            gpool_num_channels: 32,
            ..ModelInfoForTuning::default()
        };
        let cases = get_gemm_tune_cases(&info, true, true);
        let pairs: Vec<(i32, i32)> = cases
            .iter()
            .map(|c| (c.in_channels, c.out_channels))
            .collect();
        assert_eq!(
            pairs,
            [
                (128, 128),
                (128, 128),
                (128, 128),
                (128, 96),
                (128, 32),
                (160, 160)
            ]
        );
        assert_eq!(get_max_channels_from_tune_cases(&cases), 160);
        assert_eq!(cases[0].weight, 0.0);
    }

    #[test]
    fn padded_buffer_values_skip_the_padding() {
        let s = Padded3d {
            batch_size: 2,
            y_size: 1,
            y_size_padded: 2,
            x_size: 2,
            x_size_padded: 3,
        };
        let values = padded_3d_values("x", s, 2.0);
        let mut rand = Rand::from_seed("x");
        let mut next = || rand.next_f64() * 2.0;
        let row = |a: f64, b: f64| [a, b, 0.0, 0.0, 0.0, 0.0];
        let want: Vec<f64> = [row(next(), next()), row(next(), next())].concat();
        assert_eq!(values, want);
    }
}
