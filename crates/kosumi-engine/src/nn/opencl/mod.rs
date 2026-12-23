//! The OpenCL backend, translated from KataGo 1.19.0 `cpp/neuralnet/openclbackend.cpp`,
//! `openclhelpers.cpp`, `opencltuner.cpp` and `openclkernels.cpp`, with KataGo's kernels as they
//! are. Differences from KataGo are in DIFFERENCES.md: the evaluator hands this backend
//! NHWC inputs and takes NHWC outputs, so the inputs and outputs are transposed on the CPU
//! around KataGo's NCHW net; the compute handles are kept in a pool, one for each server thread
//! that runs at once, rather than owned by the server threads.

#[expect(dead_code, reason = "KataGo's, unused by KataGo's backend as well")]
pub(crate) mod ffi;
#[expect(dead_code, reason = "KataGo's, unused by KataGo's backend as well")]
pub(crate) mod helpers;
mod kernels;
mod layers;
#[expect(dead_code, reason = "KataGo's, unused by KataGo's backend as well")]
pub(crate) mod tune_params;
mod tuner;

use std::path::{Path, PathBuf};
use std::sync::Arc;

use half::f16;

use self::ffi::{ClCommandQueue, ClContext, ClDeviceId};
use self::helpers::{
    CommandQueue, DeviceInfo, DevicesContext, Kernel, Program, check_err, compile_program,
    round_up_to_multiple_int,
};
use self::kernels as k;
use self::layers::{Buffers, Model, ScratchBuffers};
use self::tune_params::{HGemmWmmaNchwParams, OpenCLTuneParams, TUNER_VERSION};
use super::backend::{
    self, BackendError, BatchPolicy, ContextParams, HandleParams, LoadedModel, LogSink,
    ModelHeader, NetInput, NetOutput,
};
use super::desc::{Block, ModelDesc, ModelError};
use super::inputs::MAX_BOARD_LEN;
use super::tensor_limits::for_each_block_conv;
use crate::messages::LineWriter;

/// KataGo's `enabled_t` for `useFP16`: `None` is `auto`.
pub(crate) type Enabled = Option<bool>;

/// The settings of KataGo's OpenCL backend, from the config: `openclUseFP16`/`useFP16`,
/// `homeDataDir`, `openclTunerFile`, `openclReTunePerBoardSize` and `openclDeviceToUse`
/// (KataGo 1.19.0 `cpp/program/setup.cpp` and `openclbackend.cpp` `createComputeContext`).
#[derive(Debug, Clone)]
pub(crate) struct OpenClSettings {
    /// `useFP16`: `None` for `auto`.
    pub fp16: Enabled,
    /// KataGo `homeDataDir`, where the tune files are kept under `opencltuning`.
    pub home_data_dir: PathBuf,
    /// `openclTunerFile`: the tune file to use, instead of the default one.
    pub tuner_file: Option<PathBuf>,
    /// `openclReTunePerBoardSize`.
    pub retune_per_board_size: bool,
    /// `openclDeviceToUse`: the device's index among OpenCL's, -1 for the most desirable.
    pub gpu_idx: i32,
}

impl OpenClSettings {
    /// KataGo's defaults but `useFP16`, which is `fp16`: the default home data directory and
    /// tune file, the most desirable device. Outside the engine (`selfcheck`, the tests'
    /// tools), the environment variable `KOSUMI_OPENCL_TUNER_FILE` names the tune file, as
    /// `openclTunerFile` does in the config, and `KOSUMI_OPENCL_USE_FP16` (`true`, `false`
    /// or `auto`) `useFP16` (DIFFERENCES.md).
    pub(crate) fn new(fp16: bool) -> Self {
        let home_data_dir = if cfg!(windows) {
            std::env::current_exe()
                .ok()
                .and_then(|p| p.parent().map(PathBuf::from))
                .unwrap_or_default()
                .join("KataGoData")
        } else {
            std::env::var_os("HOME").map_or_else(
                || PathBuf::from("./.katago"),
                |h| PathBuf::from(h).join(".katago"),
            )
        };
        // KOSUMI_OPENCL_USE_FP16 (true, false or auto) overrides it, for selfcheck.
        let fp16 = match std::env::var("KOSUMI_OPENCL_USE_FP16").as_deref() {
            Ok("auto") => None,
            Ok("true") => Some(true),
            Ok("false") => Some(false),
            _ => Some(fp16),
        };
        Self {
            fp16,
            home_data_dir,
            tuner_file: std::env::var_os("KOSUMI_OPENCL_TUNER_FILE").map(PathBuf::from),
            retune_per_board_size: false,
            gpu_idx: -1,
        }
    }
}

/// The model's sizes the tuner and the tune file's name use. KataGo
/// `OpenCLTuner::ModelInfoForTuning`.
#[derive(Debug, Clone, Copy, Default)]
pub(crate) struct ModelInfoForTuning {
    pub max_conv_channels_1x1: i32,
    pub max_conv_channels_3x3: i32,
    pub trunk_num_channels: i32,
    pub mid_num_channels: i32,
    pub regular_num_channels: i32,
    pub gpool_num_channels: i32,
    pub model_version: i32,
    pub transformer_head_dim: i32,
    pub transformer_v_head_dim: i32,
    pub transformer_num_heads: i32,
    pub transformer_num_kv_heads: i32,
    pub transformer_ffn_channels: i32,
}

/// KataGo `findTransformerInfo`.
fn find_transformer_info(blocks: &[Block], info: &mut ModelInfoForTuning) {
    for block in blocks {
        match block {
            Block::TransformerAttention(a) => {
                info.transformer_head_dim = a.q_head_dim;
                info.transformer_v_head_dim = a.v_head_dim;
                info.transformer_num_heads = a.num_heads;
                info.transformer_num_kv_heads = a.num_kv_heads;
            }
            Block::TransformerFfn(f) => info.transformer_ffn_channels = f.ffn_channels,
            Block::NestedBottleneck(b) => find_transformer_info(&b.blocks, info),
            _ => {}
        }
    }
}

impl ModelInfoForTuning {
    /// KataGo `ModelInfoForTuning::ofDesc`.
    pub(crate) fn of_desc(desc: &ModelDesc) -> Self {
        let max_conv_channels = |x: i32, y: i32| {
            let mut c = 0;
            let mut f = |d: &super::desc::ConvLayerDesc| {
                if d.conv_x_size == x && d.conv_y_size == y {
                    c = c.max(d.in_channels).max(d.out_channels);
                }
            };
            // KataGo `ModelDesc::iterConvLayers`: the trunk, then the heads.
            f(&desc.trunk.initial_conv);
            for_each_block_conv(&desc.trunk.blocks, &mut f);
            f(&desc.policy_head.p1_conv);
            f(&desc.policy_head.g1_conv);
            f(&desc.policy_head.p2_conv);
            f(&desc.value_head.v1_conv);
            f(&desc.value_head.v_ownership_conv);
            c
        };
        let mut info = Self {
            max_conv_channels_1x1: max_conv_channels(1, 1),
            max_conv_channels_3x3: max_conv_channels(3, 3),
            trunk_num_channels: desc.trunk.trunk_num_channels,
            mid_num_channels: desc.trunk.mid_num_channels,
            regular_num_channels: desc.trunk.regular_num_channels,
            gpool_num_channels: desc.trunk.gpool_num_channels,
            model_version: desc.model_version,
            ..Self::default()
        };
        find_transformer_info(&desc.trunk.blocks, &mut info);
        info
    }
}

/// KataGo `OpenCLTuner::defaultDirectory`.
fn default_directory(home_data_dir: &Path) -> PathBuf {
    home_data_dir.join("opencltuning")
}

/// KataGo `OpenCLTuner::defaultFileName`.
pub(crate) fn default_file_name(
    gpu_name: &str,
    nn_x_len: i32,
    nn_y_len: i32,
    info: &ModelInfoForTuning,
) -> String {
    let gpu_name_for_file: String = gpu_name
        .chars()
        .filter(char::is_ascii_alphanumeric)
        .collect();
    if info.transformer_head_dim > 0 {
        format!(
            "tune{TUNER_VERSION}_gpu{gpu_name_for_file}_x{nn_x_len}_y{nn_y_len}_c{}_m{}_h{}_mv{}.txt",
            info.trunk_num_channels,
            info.mid_num_channels,
            info.transformer_head_dim,
            info.model_version
        )
    } else {
        format!(
            "tune{TUNER_VERSION}_gpu{gpu_name_for_file}_x{nn_x_len}_y{nn_y_len}_c{}_mv{}.txt",
            info.trunk_num_channels, info.model_version
        )
    }
}

/// KataGo `loadFromTunerFile`.
fn load_from_tuner_file(file: &Path, log: &LogSink) -> Result<OpenCLTuneParams, String> {
    let loaded = OpenCLTuneParams::load(file)?;
    if !loaded.is_valid() {
        return Err(format!(
            "Loaded parameters in {} were not valid!",
            file.display()
        ));
    }
    log(&format!(
        "Loaded tuning parameters from: {}",
        file.display()
    ));
    Ok(loaded)
}

/// KataGo `OpenCLTuner::loadOrAutoTune`: the tune file's parameters, or, when there is none,
/// the device's tuned now and saved where KataGo saves them.
fn load_or_auto_tune(
    settings: &OpenClSettings,
    gpu_name: &str,
    gpu_idx_for_tuning: i32,
    mut nn_x_len: i32,
    mut nn_y_len: i32,
    info: &ModelInfoForTuning,
    log: &LogSink,
) -> Result<OpenCLTuneParams, BackendError> {
    if let Some(file) = &settings.tuner_file {
        return load_from_tuner_file(file, log).map_err(BackendError);
    }
    let dir = default_directory(&settings.home_data_dir);
    // KataGo's defaultDirectory(true, ...) makes the directory.
    std::fs::create_dir_all(&dir).map_err(|e| {
        BackendError(format!(
            "could not make the directory {}: {e}",
            dir.display()
        ))
    })?;
    let mut file = dir.join(default_file_name(gpu_name, nn_x_len, nn_y_len, info));
    // Try loading the config for the proper size
    if let Ok(p) = load_from_tuner_file(&file, log) {
        return Ok(p);
    }
    // If not re-tuning per board size, then check if the tune config for the full size is there
    // And set the nnXLen and nnYLen we'll use for tuning to the full size
    if !settings.retune_per_board_size {
        nn_x_len = MAX_BOARD_LEN as i32;
        nn_y_len = MAX_BOARD_LEN as i32;
        file = dir.join(default_file_name(gpu_name, nn_x_len, nn_y_len, info));
        if let Ok(p) = load_from_tuner_file(&file, log) {
            return Ok(p);
        }
    }

    // No configs found at all, so now autotune
    log(&format!(
        "No existing tuning parameters found or parseable or valid at: {}",
        file.display()
    ));
    log("Performing autotuning");
    log("*** On some systems, this may take several minutes, please be patient ***");

    let all_device_infos = DeviceInfo::get_all_device_infos_on_system(&mut |line| log(&line))?;
    let Some(device_info) = usize::try_from(gpu_idx_for_tuning)
        .ok()
        .and_then(|i| all_device_infos.get(i))
    else {
        return Err(BackendError(format!(
            "Requested gpuIdxForTuning for autotuning was not a valid device: {gpu_idx_for_tuning}"
        )));
    };
    if device_info.name != gpu_name {
        return Err(BackendError(format!(
            "Requested gpuIdxForTuning for autotuning expected a device with name {gpu_name} but found a device with name {}",
            device_info.name
        )));
    }
    let enable_profiling = true;
    let devices_context = DevicesContext::new(
        &all_device_infos,
        &[gpu_idx_for_tuning],
        &mut |line| log(&line),
        enable_profiling,
    )?;
    let request = tuner::TuneRequest {
        gpu_idx: gpu_idx_for_tuning,
        batch_size: tuner::DEFAULT_BATCH_SIZE,
        nn_x_len,
        nn_y_len,
        test_fp16: tuner::TestFp16Modes::AUTO,
        model_info: info,
        full: false,
        winograd_3x3_tile_size: tuner::DEFAULT_WINOGRAD_3X3_TILE_SIZE,
        // KataGo leaves both off; `KOSUMI_OPENCL_TUNER_VERBOSE=1` turns them on, to see
        // why configs were passed over.
        verbose: {
            let on = std::env::var("KOSUMI_OPENCL_TUNER_VERBOSE").is_ok_and(|v| v == "1");
            tuner::Verbosity {
                errors: on,
                tuner: on,
            }
        },
    };
    let results = tuner::tune(
        &OpenCLTuneParams::default(),
        &all_device_infos,
        &devices_context,
        &request,
        &mut LineWriter::new(Arc::clone(log)),
        log,
    )?;
    OpenCLTuneParams::save(&file, &results).map_err(BackendError)?;
    log(&format!("Done tuning, saved results to {}", file.display()));
    Ok(results)
}

/// KataGo `CompiledPrograms`: each kernel's program, compiled once per device.
struct CompiledPrograms {
    tune_params: OpenCLTuneParams,
    using_fp16_storage: bool,
    using_fp16_compute: bool,
    using_fp16_tensor_cores: bool,
    using_fp16_tensor_cores_for_1x1: bool,
    conv2d_nchw: Program,
    winograd_conv3x3_transform: Program,
    winograd_conv3x3_bn_relu_transform: Program,
    winograd_conv3x3_bn_mish_transform: Program,
    winograd_conv3x3_bn_mish_scale8_transform: Program,
    winograd_conv3x3_bn_silu_transform: Program,
    winograd_conv3x3_untransform: Program,
    winograd_conv5x5_transform: Program,
    winograd_conv5x5_bn_relu_transform: Program,
    winograd_conv5x5_bn_mish_transform: Program,
    winograd_conv5x5_bn_mish_scale8_transform: Program,
    winograd_conv5x5_bn_silu_transform: Program,
    winograd_conv5x5_untransform: Program,
    scale_bias_mask: Program,
    scale_bias_mask_relu: Program,
    scale_bias_mask_mish: Program,
    scale_bias_mask_mish_scale8: Program,
    scale_bias_mask_silu: Program,
    transformer_rms_norm: Program,
    transformer_spatial_rms_norm_sum_sq: Program,
    transformer_spatial_rms_norm_reduce: Program,
    transformer_spatial_rms_norm_apply: Program,
    transformer_apply_rope: Program,
    transformer_swiglu: Program,
    add_point_wise: Program,
    sum_channels_nchw: Program,
    g_pool_channels_nchw_mask: Program,
    value_head_pool_channels_nchw: Program,
    add_channel_biases_nchw: Program,
    add_c_biases_nc: Program,
    add_c_biases_nc_relu: Program,
    add_c_biases_nc_mish: Program,
    add_c_biases_nc_mish_scale8: Program,
    add_c_biases_nc_silu: Program,
    extract_channel0_nchw: Program,
    xgemm_direct: Program,
    xgemm_direct_always_fp32: Program,
    xgemm: Program,
    hgemm_wmma_nchw: Option<Program>,
}

impl CompiledPrograms {
    /// KataGo `CompiledPrograms::CompiledPrograms`.
    fn new(
        context: ClContext,
        devices: &[ClDeviceId],
        tune: OpenCLTuneParams,
        fp16: (bool, bool, bool, bool),
    ) -> Result<Self, BackendError> {
        let (storage, compute, tensor_cores, tensor_cores_1x1) = fp16;
        let mut fp16_opts = String::new();
        if storage {
            fp16_opts += k::FP16_STORAGE_DEFINE;
        }
        if compute {
            fp16_opts += k::FP16_COMPUTE_DEFINE;
        }
        let c = |name: &str, src: &str, opts: String| {
            compile_program(name, context, devices, src, &opts)
        };
        let conv3 = tune.conv3x3.compile_options() + &fp16_opts;
        let conv5 = tune.conv5x5.compile_options() + &fp16_opts;
        let bn = k::WINOGRAD_BN_ACT_TRANSFORM_NCHW;
        let sbm = k::SCALE_BIAS_MASK_ACT_NCHW;
        let acb = k::ADD_C_BIASES_NC_ACT;
        let xgemm = if tensor_cores {
            c(
                "hgemmWmmaProgram",
                k::HGEMM_WMMA,
                tune.h_gemm_wmma.compile_options() + &fp16_opts,
            )?
        } else if compute {
            c(
                "xgemmProgram",
                k::XGEMM,
                tune.x_gemm16.compile_options() + &fp16_opts,
            )?
        } else {
            c(
                "xgemmProgram",
                k::XGEMM,
                tune.x_gemm.compile_options() + &fp16_opts,
            )?
        };
        let hgemm_wmma_nchw = if tensor_cores && tensor_cores_1x1 {
            Some(c(
                "hgemmWmmaNCHWProgram",
                k::HGEMM_WMMA_NCHW,
                tune.h_gemm_wmma_nchw.compile_options() + &fp16_opts,
            )?)
        } else {
            None
        };
        Ok(Self {
            conv2d_nchw: c("conv2dNCHWProgram", k::CONV2D_NCHW, fp16_opts.clone())?,
            winograd_conv3x3_transform: c(
                "winogradConv3x3NCHWTransformProgram",
                k::WINOGRAD_TRANSFORM_NCHW,
                conv3.clone(),
            )?,
            winograd_conv3x3_bn_relu_transform: c(
                "winogradConv3x3NCHWBNReluTransformProgram",
                bn,
                conv3.clone() + k::ACT_RELU_DEFINE,
            )?,
            winograd_conv3x3_bn_mish_transform: c(
                "winogradConv3x3NCHWBNMishTransformProgram",
                bn,
                conv3.clone() + k::ACT_MISH_DEFINE,
            )?,
            winograd_conv3x3_bn_mish_scale8_transform: c(
                "winogradConv3x3NCHWBNMishScale8TransformProgram",
                bn,
                conv3.clone() + k::ACT_MISH_SCALE8_DEFINE,
            )?,
            winograd_conv3x3_bn_silu_transform: c(
                "winogradConv3x3NCHWBNSiluTransformProgram",
                bn,
                conv3.clone() + k::ACT_SILU_DEFINE,
            )?,
            winograd_conv3x3_untransform: c(
                "winogradConv3x3NCHWUntransformProgram",
                k::WINOGRAD_UNTRANSFORM_NCHW,
                conv3,
            )?,
            winograd_conv5x5_transform: c(
                "winogradConv5x5NCHWTransformProgram",
                k::WINOGRAD_TRANSFORM_NCHW,
                conv5.clone(),
            )?,
            winograd_conv5x5_bn_relu_transform: c(
                "winogradConv5x5NCHWBNReluTransformProgram",
                bn,
                conv5.clone() + k::ACT_RELU_DEFINE,
            )?,
            winograd_conv5x5_bn_mish_transform: c(
                "winogradConv5x5NCHWBNMishTransformProgram",
                bn,
                conv5.clone() + k::ACT_MISH_DEFINE,
            )?,
            winograd_conv5x5_bn_mish_scale8_transform: c(
                "winogradConv5x5NCHWBNMishScale8TransformProgram",
                bn,
                conv5.clone() + k::ACT_MISH_SCALE8_DEFINE,
            )?,
            winograd_conv5x5_bn_silu_transform: c(
                "winogradConv5x5NCHWBNSiluTransformProgram",
                bn,
                conv5.clone() + k::ACT_SILU_DEFINE,
            )?,
            winograd_conv5x5_untransform: c(
                "winogradConv5x5NCHWUntransformProgram",
                k::WINOGRAD_UNTRANSFORM_NCHW,
                conv5,
            )?,
            scale_bias_mask: c(
                "scaleBiasMaskNCHWProgram",
                sbm,
                fp16_opts.clone() + k::ACT_IDEN_DEFINE,
            )?,
            scale_bias_mask_relu: c(
                "scaleBiasMaskReluNCHWProgram",
                sbm,
                fp16_opts.clone() + k::ACT_RELU_DEFINE,
            )?,
            scale_bias_mask_mish: c(
                "scaleBiasMaskMishNCHWProgram",
                sbm,
                fp16_opts.clone() + k::ACT_MISH_DEFINE,
            )?,
            scale_bias_mask_mish_scale8: c(
                "scaleBiasMaskMishScale8NCHWProgram",
                sbm,
                fp16_opts.clone() + k::ACT_MISH_SCALE8_DEFINE,
            )?,
            scale_bias_mask_silu: c(
                "scaleBiasMaskSiluNCHWProgram",
                sbm,
                fp16_opts.clone() + k::ACT_SILU_DEFINE,
            )?,
            transformer_rms_norm: c(
                "transformerRMSNormProgram",
                k::TRANSFORMER_RMS_NORM,
                tune.transformer_rms_norm.compile_options() + " " + &fp16_opts,
            )?,
            transformer_spatial_rms_norm_sum_sq: c(
                "transformerSpatialRMSNormSumSqProgram",
                k::TRANSFORMER_SPATIAL_RMS_NORM_SUM_SQ,
                tune.spatial_rms_norm.reduce_compile_options() + &fp16_opts,
            )?,
            transformer_spatial_rms_norm_reduce: c(
                "transformerSpatialRMSNormReduceProgram",
                k::TRANSFORMER_SPATIAL_RMS_NORM_REDUCE,
                tune.spatial_rms_norm.reduce_compile_options(),
            )?,
            transformer_spatial_rms_norm_apply: c(
                "transformerSpatialRMSNormApplyProgram",
                k::TRANSFORMER_SPATIAL_RMS_NORM_APPLY,
                tune.spatial_rms_norm.apply_compile_options() + &fp16_opts,
            )?,
            transformer_apply_rope: c(
                "transformerApplyRoPEProgram",
                k::TRANSFORMER_APPLY_ROPE,
                fp16_opts.clone(),
            )?,
            transformer_swiglu: c(
                "transformerSwiGLUProgram",
                k::TRANSFORMER_SWIGLU,
                tune.point_wise.compile_options() + " " + &fp16_opts,
            )?,
            add_point_wise: c(
                "addPointWiseProgram",
                k::ADD_POINT_WISE,
                tune.point_wise.compile_options() + " " + &fp16_opts,
            )?,
            sum_channels_nchw: c(
                "sumChannelsNCHWProgram",
                k::SUM_CHANNELS_NCHW,
                tune.g_pool.compile_options() + &fp16_opts,
            )?,
            g_pool_channels_nchw_mask: c(
                "gPoolChannelsNCHWMaskProgram",
                k::G_POOL_CHANNELS_NCHW_MASK,
                tune.g_pool.compile_options() + &fp16_opts,
            )?,
            value_head_pool_channels_nchw: c(
                "valueHeadPoolChannelsNCHWProgram",
                k::VALUE_HEAD_POOL_CHANNELS_NCHW,
                tune.g_pool.compile_options() + &fp16_opts,
            )?,
            add_channel_biases_nchw: c(
                "addChannelBiasesNCHWProgram",
                k::ADD_CHANNEL_BIASES_NCHW,
                tune.add_channel_biases_nchw.compile_options() + " " + &fp16_opts,
            )?,
            add_c_biases_nc: c(
                "addCBiasesNCProgram",
                acb,
                fp16_opts.clone() + k::ACT_IDEN_DEFINE,
            )?,
            add_c_biases_nc_relu: c(
                "addCBiasesNCReluProgram",
                acb,
                fp16_opts.clone() + k::ACT_RELU_DEFINE,
            )?,
            add_c_biases_nc_mish: c(
                "addCBiasesNCMishProgram",
                acb,
                fp16_opts.clone() + k::ACT_MISH_DEFINE,
            )?,
            add_c_biases_nc_mish_scale8: c(
                "addCBiasesNCMishScale8Program",
                acb,
                fp16_opts.clone() + k::ACT_MISH_SCALE8_DEFINE,
            )?,
            add_c_biases_nc_silu: c(
                "addCBiasesNCSiluProgram",
                acb,
                fp16_opts.clone() + k::ACT_SILU_DEFINE,
            )?,
            extract_channel0_nchw: c(
                "extractChannel0NCHWProgram",
                k::EXTRACT_CHANNEL0_NCHW,
                fp16_opts.clone(),
            )?,
            xgemm_direct: c(
                "xgemmDirectProgram",
                k::XGEMM_DIRECT,
                tune.x_gemm_direct.compile_options() + &fp16_opts + " -DROUTINE_GEMMSTRIDEDBATCHED",
            )?,
            xgemm_direct_always_fp32: c(
                "xgemmDirectProgramAlwaysFP32",
                k::XGEMM_DIRECT,
                tune.x_gemm_direct.compile_options() + " -DROUTINE_GEMMBATCHED",
            )?,
            xgemm,
            hgemm_wmma_nchw,
            tune_params: tune,
            using_fp16_storage: storage,
            using_fp16_compute: compute,
            using_fp16_tensor_cores: tensor_cores,
            using_fp16_tensor_cores_for_1x1: tensor_cores_1x1,
        })
    }
}

/// Which fp16 paths to use, from `useFP16` and what the tuning found the device can do.
/// KataGo `ComputeContext::ComputeContext`.
fn fp16_paths(mode: Enabled, tune: &OpenCLTuneParams, log: &LogSink) -> (bool, bool, bool, bool) {
    let (storage, compute, tensor_cores, tensor_cores_1x1) = match mode {
        Some(true) => {
            if !tune.can_use_fp16_storage
                && !tune.can_use_fp16_compute
                && !tune.can_use_fp16_tensor_cores
                && !tune.can_use_fp16_tensor_cores_for_1x1
            {
                log(
                    "Warning: No FP16 support found at all on this device during tuning, but useFP16 is true, trying fp16 storage",
                );
                (true, false, false, false)
            } else {
                (
                    tune.can_use_fp16_storage,
                    tune.can_use_fp16_compute
                        && (tune.should_use_fp16_compute
                            || (tune.can_use_fp16_storage && !tune.can_use_fp16_tensor_cores)),
                    tune.can_use_fp16_tensor_cores,
                    tune.can_use_fp16_tensor_cores_for_1x1,
                )
            }
        }
        None => (
            tune.should_use_fp16_storage,
            tune.should_use_fp16_compute,
            tune.should_use_fp16_tensor_cores,
            tune.should_use_fp16_tensor_cores_for_1x1,
        ),
        Some(false) => (false, false, false, false),
    };
    // Tensor cores for 1x1 convolutions only go with those for the batched matrix multiplies:
    // the tuner only recommends that, and the 1x1 kernel is only compiled then.
    (
        storage,
        compute,
        tensor_cores,
        tensor_cores && tensor_cores_1x1,
    )
}

/// Refuses a system whose OpenCL devices are all CPUs, for [`backend::BackendKind::Auto`]. With no
/// device or no OpenCL at all, the start that follows says so.
pub(crate) fn check_not_only_cpus() -> Result<(), BackendError> {
    ffi::api().map_err(BackendError)?;
    let devices = DeviceInfo::get_all_device_infos_on_system(&mut |_| {})?;
    let types: Vec<_> = devices.iter().map(|d| d.device_type).collect();
    if only_cpus(&types) {
        return Err(BackendError(format!(
            "OpenCL: the only device is the CPU ({}), where the CPU backend is faster",
            devices[0].name
        )));
    }
    Ok(())
}

/// Whether there are devices, of these types, and each is a CPU and nothing else.
fn only_cpus(device_types: &[ffi::ClBitfield]) -> bool {
    !device_types.is_empty() && device_types.iter().all(|&t| helpers::is_only_a_cpu(t))
}

/// KataGo `ComputeContext`, for the one device this engine uses.
struct ComputeContext {
    nn_x_len: i32,
    nn_y_len: i32,
    devices_context: DevicesContext,
    compiled_programs: CompiledPrograms,
}

impl ComputeContext {
    /// KataGo `NeuralNet::createComputeContext` with `ComputeContext::ComputeContext`.
    fn new(
        settings: &OpenClSettings,
        nn_x_len: i32,
        nn_y_len: i32,
        info: &ModelInfoForTuning,
        log: &LogSink,
    ) -> Result<Self, BackendError> {
        ffi::api().map_err(BackendError)?;
        let all_device_infos = DeviceInfo::get_all_device_infos_on_system(&mut |line| log(&line))?;
        let devices_context = DevicesContext::new(
            &all_device_infos,
            &[settings.gpu_idx],
            &mut |line| log(&line),
            false,
        )?;
        let device = &devices_context.devices_to_use[0];
        let tune = load_or_auto_tune(
            settings,
            &device.info.name,
            device.info.gpu_idx,
            nn_x_len,
            nn_y_len,
            info,
            log,
        )?;
        let fp16 = fp16_paths(settings.fp16, &tune, log);
        let compiled_programs =
            CompiledPrograms::new(device.context, &[device.info.device_id], tune, fp16)?;
        Ok(Self {
            nn_x_len,
            nn_y_len,
            devices_context,
            compiled_programs,
        })
    }
}

/// KataGo `ComputeHandleInternal`: a queue of its own and this handle's own kernels, whose
/// arguments only the thread holding the handle sets.
pub(crate) struct ComputeHandleInternal {
    pub cl_context: ClContext,
    pub command_queue: ClCommandQueue,
    pub tune_params: OpenCLTuneParams,
    pub nn_x_len: i32,
    pub nn_y_len: i32,
    /// nnXLen*nnYLen rounded up for spatial alignment
    pub padded_nn_xy_len: i32,
    pub using_fp16_storage: bool,
    pub using_fp16_compute: bool,
    pub using_fp16_tensor_cores: bool,
    pub using_fp16_tensor_cores_for_1x1: bool,
    pub conv2d_nchw: Kernel,
    pub winograd_conv3x3_transform: Kernel,
    pub winograd_conv3x3_bn_relu_transform: Kernel,
    pub winograd_conv3x3_bn_mish_transform: Kernel,
    pub winograd_conv3x3_bn_mish_scale8_transform: Kernel,
    pub winograd_conv3x3_bn_silu_transform: Kernel,
    pub winograd_conv3x3_untransform: Kernel,
    pub winograd_conv5x5_transform: Kernel,
    pub winograd_conv5x5_bn_relu_transform: Kernel,
    pub winograd_conv5x5_bn_mish_transform: Kernel,
    pub winograd_conv5x5_bn_mish_scale8_transform: Kernel,
    pub winograd_conv5x5_bn_silu_transform: Kernel,
    pub winograd_conv5x5_untransform: Kernel,
    pub scale_bias_mask: Kernel,
    pub scale_bias_mask_relu: Kernel,
    pub scale_bias_mask_mish: Kernel,
    pub scale_bias_mask_mish_scale8: Kernel,
    pub scale_bias_mask_silu: Kernel,
    pub transformer_rms_norm: Kernel,
    pub transformer_spatial_rms_norm_sum_sq: Kernel,
    pub transformer_spatial_rms_norm_reduce: Kernel,
    pub transformer_spatial_rms_norm_apply: Kernel,
    pub transformer_apply_rope: Kernel,
    pub transformer_swiglu: Kernel,
    pub add_point_wise: Kernel,
    pub sum_channels_nchw: Kernel,
    pub g_pool_channels_nchw_mask: Kernel,
    pub value_head_pool_channels_nchw: Kernel,
    pub add_channel_biases_nchw: Kernel,
    pub add_c_biases_nc: Kernel,
    pub add_c_biases_nc_relu: Kernel,
    pub add_c_biases_nc_mish: Kernel,
    pub add_c_biases_nc_mish_scale8: Kernel,
    pub add_c_biases_nc_silu: Kernel,
    pub extract_channel0_nchw: Kernel,
    pub xgemm_direct_batched_tt_always_fp32: Kernel,
    pub xgemm_direct_strided_batched_nn: Kernel,
    pub xgemm_batched_nn: Kernel,
    pub hgemm_wmma_nchw: Option<Kernel>,
    /// The device, for the attention program compiled on first use.
    pub device_id: ClDeviceId,
    /// Shared transformer attention kernel set (lazily created)
    attn_kernel_set: std::cell::OnceCell<layers::TransformerAttentionKernelSet>,
    /// Owns `command_queue`.
    _queue: CommandQueue,
}

impl ComputeHandleInternal {
    /// KataGo `ComputeHandleInternal::ComputeHandleInternal`.
    fn new(ctx: &ComputeContext) -> Result<Self, BackendError> {
        let device = &ctx.devices_context.devices_to_use[0];
        let p = &ctx.compiled_programs;
        let tune_params = p.tune_params;
        // A queue for each handle, so that several server threads on one device do not wait for
        // each other. Handles share no buffers or kernels, so nothing else has to be ordered.
        let queue = CommandQueue::new(device.context, device.info.device_id)?;
        Ok(Self {
            cl_context: device.context,
            command_queue: queue.0,
            nn_x_len: ctx.nn_x_len,
            nn_y_len: ctx.nn_y_len,
            padded_nn_xy_len: tune_params.get_padded_nn_xy_len(
                ctx.nn_x_len,
                ctx.nn_y_len,
                p.using_fp16_tensor_cores_for_1x1,
            ),
            using_fp16_storage: p.using_fp16_storage,
            using_fp16_compute: p.using_fp16_compute,
            using_fp16_tensor_cores: p.using_fp16_tensor_cores,
            using_fp16_tensor_cores_for_1x1: p.using_fp16_tensor_cores_for_1x1,
            conv2d_nchw: Kernel::new(&p.conv2d_nchw, "conv2dNCHW")?,
            winograd_conv3x3_transform: Kernel::new(&p.winograd_conv3x3_transform, "transform")?,
            winograd_conv3x3_bn_relu_transform: Kernel::new(
                &p.winograd_conv3x3_bn_relu_transform,
                "bnActTransform",
            )?,
            winograd_conv3x3_bn_mish_transform: Kernel::new(
                &p.winograd_conv3x3_bn_mish_transform,
                "bnActTransform",
            )?,
            winograd_conv3x3_bn_mish_scale8_transform: Kernel::new(
                &p.winograd_conv3x3_bn_mish_scale8_transform,
                "bnActTransform",
            )?,
            winograd_conv3x3_bn_silu_transform: Kernel::new(
                &p.winograd_conv3x3_bn_silu_transform,
                "bnActTransform",
            )?,
            winograd_conv3x3_untransform: Kernel::new(
                &p.winograd_conv3x3_untransform,
                "untransform",
            )?,
            winograd_conv5x5_transform: Kernel::new(&p.winograd_conv5x5_transform, "transform")?,
            winograd_conv5x5_bn_relu_transform: Kernel::new(
                &p.winograd_conv5x5_bn_relu_transform,
                "bnActTransform",
            )?,
            winograd_conv5x5_bn_mish_transform: Kernel::new(
                &p.winograd_conv5x5_bn_mish_transform,
                "bnActTransform",
            )?,
            winograd_conv5x5_bn_mish_scale8_transform: Kernel::new(
                &p.winograd_conv5x5_bn_mish_scale8_transform,
                "bnActTransform",
            )?,
            winograd_conv5x5_bn_silu_transform: Kernel::new(
                &p.winograd_conv5x5_bn_silu_transform,
                "bnActTransform",
            )?,
            winograd_conv5x5_untransform: Kernel::new(
                &p.winograd_conv5x5_untransform,
                "untransform",
            )?,
            scale_bias_mask: Kernel::new(&p.scale_bias_mask, "scaleBiasMaskActNCHW")?,
            scale_bias_mask_relu: Kernel::new(&p.scale_bias_mask_relu, "scaleBiasMaskActNCHW")?,
            scale_bias_mask_mish: Kernel::new(&p.scale_bias_mask_mish, "scaleBiasMaskActNCHW")?,
            scale_bias_mask_mish_scale8: Kernel::new(
                &p.scale_bias_mask_mish_scale8,
                "scaleBiasMaskActNCHW",
            )?,
            scale_bias_mask_silu: Kernel::new(&p.scale_bias_mask_silu, "scaleBiasMaskActNCHW")?,
            transformer_rms_norm: Kernel::new(&p.transformer_rms_norm, "transformerRMSNorm")?,
            transformer_spatial_rms_norm_sum_sq: Kernel::new(
                &p.transformer_spatial_rms_norm_sum_sq,
                "transformerSpatialRMSNormSumSq",
            )?,
            transformer_spatial_rms_norm_reduce: Kernel::new(
                &p.transformer_spatial_rms_norm_reduce,
                "transformerSpatialRMSNormReduce",
            )?,
            transformer_spatial_rms_norm_apply: Kernel::new(
                &p.transformer_spatial_rms_norm_apply,
                "transformerSpatialRMSNormApply",
            )?,
            transformer_apply_rope: Kernel::new(&p.transformer_apply_rope, "transformerApplyRoPE")?,
            transformer_swiglu: Kernel::new(&p.transformer_swiglu, "transformerSwiGLU")?,
            add_point_wise: Kernel::new(&p.add_point_wise, "addPointWise")?,
            sum_channels_nchw: Kernel::new(&p.sum_channels_nchw, "sumChannelsNCHW")?,
            g_pool_channels_nchw_mask: Kernel::new(
                &p.g_pool_channels_nchw_mask,
                "gPoolChannelsNCHWMask",
            )?,
            value_head_pool_channels_nchw: Kernel::new(
                &p.value_head_pool_channels_nchw,
                "valueHeadPoolChannelsNCHW",
            )?,
            add_channel_biases_nchw: Kernel::new(
                &p.add_channel_biases_nchw,
                "addChannelBiasesNCHW",
            )?,
            add_c_biases_nc: Kernel::new(&p.add_c_biases_nc, "addCBiasesNCAct")?,
            add_c_biases_nc_relu: Kernel::new(&p.add_c_biases_nc_relu, "addCBiasesNCAct")?,
            add_c_biases_nc_mish: Kernel::new(&p.add_c_biases_nc_mish, "addCBiasesNCAct")?,
            add_c_biases_nc_mish_scale8: Kernel::new(
                &p.add_c_biases_nc_mish_scale8,
                "addCBiasesNCAct",
            )?,
            add_c_biases_nc_silu: Kernel::new(&p.add_c_biases_nc_silu, "addCBiasesNCAct")?,
            extract_channel0_nchw: Kernel::new(&p.extract_channel0_nchw, "extractChannel0NCHW")?,
            xgemm_direct_batched_tt_always_fp32: Kernel::new(
                &p.xgemm_direct_always_fp32,
                "XgemmDirectBatchedTT",
            )?,
            xgemm_direct_strided_batched_nn: Kernel::new(
                &p.xgemm_direct,
                "XgemmDirectStridedBatchedNN",
            )?,
            xgemm_batched_nn: Kernel::new(
                &p.xgemm,
                if p.using_fp16_tensor_cores {
                    "hgemmWmmaBatched"
                } else {
                    "XgemmBatched"
                },
            )?,
            hgemm_wmma_nchw: p
                .hgemm_wmma_nchw
                .as_ref()
                .map(|prog| Kernel::new(prog, "hgemmWmmaNCHW"))
                .transpose()?,
            device_id: device.info.device_id,
            attn_kernel_set: std::cell::OnceCell::new(),
            _queue: queue,
            tune_params,
        })
    }

    /// KataGo `ComputeHandleInternal::getOrCreateAttnKernels`: one attention program for the
    /// handle, compiled when the first attention block is made.
    pub(crate) fn get_or_create_attn_kernels(
        &self,
        q_head_dim: i32,
        v_head_dim: i32,
    ) -> Result<&layers::TransformerAttentionKernelSet, BackendError> {
        if let Some(set) = self.attn_kernel_set.get() {
            assert!(
                set.head_dim == q_head_dim && set.v_head_dim == v_head_dim,
                "every attention block has the same head dims"
            );
            return Ok(set);
        }
        let set = layers::TransformerAttentionKernelSet::new(self, q_head_dim, v_head_dim)?;
        Ok(self.attn_kernel_set.get_or_init(|| set))
    }

    /// KataGo `getFP16CompileOptions`.
    pub(crate) fn get_fp16_compile_options(&self) -> String {
        let mut opts = String::new();
        if self.using_fp16_storage {
            opts += k::FP16_STORAGE_DEFINE;
        }
        if self.using_fp16_compute {
            opts += k::FP16_COMPUTE_DEFINE;
        }
        opts
    }

    /// KataGo `getXGemmMPaddingMult`.
    pub(crate) fn get_xgemm_m_padding_mult(&self) -> i32 {
        self.tune_params
            .get_xgemm_m_padding_mult(self.using_fp16_compute, self.using_fp16_tensor_cores)
    }

    /// KataGo `getXGemmNPaddingMult`.
    pub(crate) fn get_xgemm_n_padding_mult(&self) -> i32 {
        self.tune_params
            .get_xgemm_n_padding_mult(self.using_fp16_compute, self.using_fp16_tensor_cores)
    }

    /// KataGo `getXGemmKPaddingMult`.
    pub(crate) fn get_xgemm_k_padding_mult(&self) -> i32 {
        self.tune_params
            .get_xgemm_k_padding_mult(self.using_fp16_compute, self.using_fp16_tensor_cores)
    }

    /// KataGo `getHGemmWmmaNCHWRequiredCDivisor`.
    pub(crate) fn get_hgemm_wmma_nchw_required_c_divisor(&self) -> i32 {
        self.tune_params.h_gemm_wmma_nchw.get_required_c_divisor()
    }
}

/// KataGo `InputBuffers`: the host's copies of one batch's inputs and outputs, NCHW.
struct InputBuffers {
    user_input_buffer: Vec<f32>,
    user_input_buffer_half: Vec<f16>,
    user_input_global_buffer: Vec<f32>,
    user_input_meta_buffer: Vec<f32>,
    policy_pass_results: Vec<f32>,
    policy_results: Vec<f32>,
    policy_results_half: Vec<f16>,
    value_results: Vec<f32>,
    score_value_results: Vec<f32>,
    ownership_results: Vec<f32>,
    ownership_results_half: Vec<f16>,
}

impl InputBuffers {
    /// KataGo `InputBuffers::InputBuffers`.
    fn new(m: &ModelDesc, max_batch_size: usize, nn_x_len: usize, nn_y_len: usize) -> Self {
        let xy = nn_x_len * nn_y_len;
        // Large enough for padded spatial dimensions (paddedNNXYLen may be larger than xy)
        let max_padded =
            round_up_to_multiple_int(xy, HGemmWmmaNchwParams::MAX_MWARP as usize) as usize;
        let n = |c: i32| c as usize * max_batch_size;
        Self {
            user_input_buffer: vec![0.0; n(m.num_input_channels) * xy],
            user_input_buffer_half: vec![f16::ZERO; n(m.num_input_channels) * max_padded],
            user_input_global_buffer: vec![0.0; n(m.num_input_global_channels)],
            user_input_meta_buffer: vec![0.0; n(m.num_input_meta_channels)],
            policy_pass_results: vec![0.0; n(m.num_policy_channels)],
            policy_results: vec![0.0; n(m.num_policy_channels) * xy],
            policy_results_half: vec![f16::ZERO; n(m.num_policy_channels) * max_padded],
            value_results: vec![0.0; n(m.num_value_channels)],
            score_value_results: vec![0.0; n(m.num_score_value_channels)],
            ownership_results: vec![0.0; n(m.num_ownership_channels) * xy],
            ownership_results_half: vec![f16::ZERO; n(m.num_ownership_channels) * max_padded],
        }
    }
}

/// KataGo `ComputeHandle`, with its `InputBuffers`.
struct ComputeHandle {
    // Dropped before `handle`, whose kernels they use.
    buffers: Buffers,
    scratch: ScratchBuffers,
    model: Model,
    handle: ComputeHandleInternal,
    input_buffers: InputBuffers,
    /// Dropped last: its programs and queue are used by all of the above.
    context: Arc<OpenCl>,
}

impl ComputeHandle {
    /// KataGo `ComputeHandle::ComputeHandle`.
    fn new(context: Arc<OpenCl>, max_batch_size: usize) -> Result<Self, BackendError> {
        let (ctx, desc) = (&context.context, context.desc.as_ref());
        let handle = ComputeHandleInternal::new(ctx)?;
        let model = Model::new(&handle, desc, max_batch_size as i32)?;
        let scratch = ScratchBuffers::new(&handle, max_batch_size as i32);
        let buffers = Buffers::new(&handle, &model)?;
        let input_buffers = InputBuffers::new(
            desc,
            max_batch_size,
            ctx.nn_x_len as usize,
            ctx.nn_y_len as usize,
        );
        Ok(Self {
            buffers,
            scratch,
            model,
            handle,
            input_buffers,
            context,
        })
    }

    /// KataGo `NeuralNet::getOutput`, from the inputs' copy into the host buffers to the
    /// reading of the outputs. The inputs arrive NHWC with their symmetry applied and the
    /// outputs leave NHWC, so the copies transpose to and from KataGo's NCHW.
    fn run_batch(&mut self, input: &NetInput<'_>) -> Result<NetOutput, BackendError> {
        let batch_size = input.batch;
        let h = &self.handle;
        let ib = &mut self.input_buffers;
        let nn_xy_len = (h.nn_x_len * h.nn_y_len) as usize;
        let padded = h.padded_nn_xy_len as usize;
        let num_spatial = self.model.num_input_channels as usize;
        let num_global = self.model.num_input_global_channels as usize;
        let num_meta = self.model.num_input_meta_channels as usize;
        let num_policy = self.model.num_policy_channels as usize;

        nhwc_to_nchw(
            &input.spatial[..batch_size * nn_xy_len * num_spatial],
            &mut ib.user_input_buffer,
            nn_xy_len,
            num_spatial,
        );
        ib.user_input_global_buffer[..batch_size * num_global]
            .copy_from_slice(&input.global[..batch_size * num_global]);
        if num_meta > 0 {
            let meta = input.meta.ok_or_else(|| {
                BackendError("OpenCL backend: the model needs SGF metadata inputs".to_owned())
            })?;
            ib.user_input_meta_buffer[..batch_size * num_meta]
                .copy_from_slice(&meta[..batch_size * num_meta]);
        }

        let queue = h.command_queue;
        let b = &self.buffers;
        // Upload input to GPU, padding from nnXYLen to paddedNNXYLen per channel
        if h.using_fp16_storage {
            let total_channels = num_spatial * batch_size;
            for c in 0..total_channels {
                for xy in 0..nn_xy_len {
                    ib.user_input_buffer_half[c * padded + xy] =
                        f16::from_f32(ib.user_input_buffer[c * nn_xy_len + xy]);
                }
                ib.user_input_buffer_half[c * padded + nn_xy_len..(c + 1) * padded].fill(f16::ZERO);
            }
            helpers::write_buffer(
                queue,
                b.input.0,
                false,
                &ib.user_input_buffer_half[..total_channels * padded],
            )?;
        } else {
            // Padding only happens with fp16 tensor cores for 1x1, which imply fp16 storage.
            assert_eq!(padded, nn_xy_len);
            helpers::write_buffer(
                queue,
                b.input.0,
                false,
                &ib.user_input_buffer[..num_spatial * nn_xy_len * batch_size],
            )?;
        }
        helpers::write_buffer(
            queue,
            b.input_global.0,
            false,
            &ib.user_input_global_buffer[..num_global * batch_size],
        )?;
        if num_meta > 0 {
            let meta_buf = b.input_meta.as_ref().map_or(std::ptr::null_mut(), |m| m.0);
            helpers::write_buffer(
                queue,
                meta_buf,
                false,
                &ib.user_input_meta_buffer[..num_meta * batch_size],
            )?;
        }

        self.model.apply(h, &self.scratch, batch_size as i32, b)?;

        helpers::blocking_read_buffer(
            queue,
            b.policy_pass.0,
            &mut ib.policy_pass_results[..num_policy * batch_size],
        )?;
        read_spatial(
            h,
            b.policy.0,
            &mut ib.policy_results,
            &mut ib.policy_results_half,
            num_policy * batch_size,
            nn_xy_len,
        )?;
        let num_value = self.model.num_value_channels as usize;
        helpers::blocking_read_buffer(
            queue,
            b.value.0,
            &mut ib.value_results[..num_value * batch_size],
        )?;
        let num_score = self.model.num_score_value_channels as usize;
        helpers::blocking_read_buffer(
            queue,
            b.score_value.0,
            &mut ib.score_value_results[..num_score * batch_size],
        )?;
        let num_ownership = self.model.num_ownership_channels as usize;
        read_spatial(
            h,
            b.ownership.0,
            &mut ib.ownership_results,
            &mut ib.ownership_results_half,
            num_ownership * batch_size,
            nn_xy_len,
        )?;

        let mut policy = vec![0.0; batch_size * nn_xy_len * num_policy];
        nchw_to_nhwc(
            &ib.policy_results[..batch_size * num_policy * nn_xy_len],
            &mut policy,
            nn_xy_len,
            num_policy,
        );
        Ok(NetOutput {
            policy,
            policy_pass: ib.policy_pass_results[..num_policy * batch_size].to_vec(),
            value: ib.value_results[..num_value * batch_size].to_vec(),
            score_value: ib.score_value_results[..num_score * batch_size].to_vec(),
            ownership: ib.ownership_results[..num_ownership * batch_size * nn_xy_len].to_vec(),
        })
    }
}

/// Reads a spatial output, unpadding from paddedNNXYLen to nnXYLen, from `getOutput`.
fn read_spatial(
    h: &ComputeHandleInternal,
    src: ffi::ClMem,
    out: &mut [f32],
    half_buf: &mut [f16],
    total_channels: usize,
    nn_xy_len: usize,
) -> Result<(), BackendError> {
    let padded = h.padded_nn_xy_len as usize;
    if h.using_fp16_storage {
        let tmp = &mut half_buf[..total_channels * padded];
        // SAFETY: the read blocks until `tmp`'s bytes are written.
        let err = unsafe {
            (ffi::cl().clEnqueueReadBuffer)(
                h.command_queue,
                src,
                ffi::CL_TRUE,
                0,
                size_of_val(tmp),
                tmp.as_mut_ptr().cast(),
                0,
                std::ptr::null(),
                std::ptr::null_mut(),
            )
        };
        check_err(err, "clEnqueueReadBuffer")?;
        for c in 0..total_channels {
            for xy in 0..nn_xy_len {
                out[c * nn_xy_len + xy] = tmp[c * padded + xy].to_f32();
            }
        }
        Ok(())
    } else {
        assert_eq!(padded, nn_xy_len);
        helpers::blocking_read_buffer(h.command_queue, src, &mut out[..total_channels * nn_xy_len])
    }
}

/// `[n][xy][c]` to `[n][c][xy]`.
fn nhwc_to_nchw(src: &[f32], dst: &mut [f32], xy: usize, c: usize) {
    for (n, row) in src.chunks_exact(xy * c).enumerate() {
        let out = &mut dst[n * xy * c..(n + 1) * xy * c];
        for (i, cell) in row.chunks_exact(c).enumerate() {
            for (ch, &v) in cell.iter().enumerate() {
                out[ch * xy + i] = v;
            }
        }
    }
}

/// `[n][c][xy]` to `[n][xy][c]`.
fn nchw_to_nhwc(src: &[f32], dst: &mut [f32], xy: usize, c: usize) {
    for (n, row) in src.chunks_exact(xy * c).enumerate() {
        let out = &mut dst[n * xy * c..(n + 1) * xy * c];
        for (ch, plane) in row.chunks_exact(xy).enumerate() {
            for (i, &v) in plane.iter().enumerate() {
                out[i * c + ch] = v;
            }
        }
    }
}

/// A model to run on KataGo's OpenCL backend.
pub(crate) struct OpenClModel {
    desc: Arc<ModelDesc>,
    settings: OpenClSettings,
}

impl OpenClModel {
    /// `desc` with scale 8 applied to it, as KataGo's `LoadedModel` does.
    ///
    /// # Errors
    ///
    /// Scale 8 cannot be applied to the model.
    pub(crate) fn new(mut desc: ModelDesc, settings: OpenClSettings) -> Result<Self, ModelError> {
        desc.apply_scale8_to_reduce_activations()?;
        Ok(Self {
            desc: Arc::new(desc),
            settings,
        })
    }
}

impl LoadedModel for OpenClModel {
    fn desc(&self) -> &ModelDesc {
        &self.desc
    }

    fn create_context(
        &self,
        params: &ContextParams,
    ) -> Result<Arc<dyn backend::ComputeContext>, ModelError> {
        Ok(Arc::new(OpenCl::new(self, params)?))
    }
}

/// The opened device with KataGo's `ComputeContext`, and what each server thread's handle is
/// made from.
struct OpenCl {
    context: ComputeContext,
    desc: Arc<ModelDesc>,
    header: ModelHeader,
    device_name: String,
}

// SAFETY: the context's OpenCL objects may be used from any thread (OpenCL 1.2 appendix A.2);
// the programs are only read.
unsafe impl Sync for OpenCl {}
// SAFETY: as for `Sync`.
unsafe impl Send for OpenCl {}

impl OpenCl {
    /// Starts OpenCL on the configured device for `model`.
    ///
    /// # Errors
    ///
    /// OpenCL or the device could not be started, the tuning parameters were not found, or the
    /// kernels did not compile.
    fn new(model: &OpenClModel, params: &ContextParams) -> Result<Self, ModelError> {
        let desc = &model.desc;
        let context = ComputeContext::new(
            &model.settings,
            params.nn_x_len as i32,
            params.nn_y_len as i32,
            &ModelInfoForTuning::of_desc(desc),
            &params.log,
        )?;
        let device_name = context.devices_context.devices_to_use[0].info.name.clone();
        Ok(Self {
            context,
            desc: Arc::clone(desc),
            header: desc.as_ref().into(),
            device_name,
        })
    }
}

impl backend::ComputeContext for OpenCl {
    fn name(&self) -> &'static str {
        "OpenCL"
    }

    fn device(&self) -> String {
        let p = &self.context.compiled_programs;
        format!(
            "{} (OpenCL, FP16Storage {} FP16Compute {} FP16TensorCores {} FP16TensorCoresFor1x1 {})",
            self.device_name,
            p.using_fp16_storage,
            p.using_fp16_compute,
            p.using_fp16_tensor_cores,
            p.using_fp16_tensor_cores_for_1x1
        )
    }

    fn batch_policy(&self) -> BatchPolicy {
        // KataGo `NeuralNet::getBatchPolicy` for OpenCL.
        BatchPolicy::Dynamic
    }

    fn model_header(&self) -> &ModelHeader {
        &self.header
    }

    fn create_handle(
        self: Arc<Self>,
        params: &HandleParams,
    ) -> Result<Box<dyn backend::ComputeHandle>, BackendError> {
        Ok(Box::new(ComputeHandle::new(self, params.max_batch_size)?))
    }
}

impl backend::ComputeHandle for ComputeHandle {
    fn is_using_fp16(&self) -> bool {
        let h = &self.handle;
        h.using_fp16_storage
            || h.using_fp16_compute
            || h.using_fp16_tensor_cores
            || h.using_fp16_tensor_cores_for_1x1
    }

    fn get_output(&mut self, input: &NetInput<'_>) -> Result<NetOutput, BackendError> {
        let ctx = &self.context.context;
        if input.x_len != ctx.nn_x_len as usize || input.y_len != ctx.nn_y_len as usize {
            return Err(BackendError(format!(
                "OpenCL backend: the net runs at {}x{}, not {}x{}",
                ctx.nn_x_len, ctx.nn_y_len, input.x_len, input.y_len
            )));
        }
        self.run_batch(input)
    }
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn tune_file_names_are_katagos() {
        let info = ModelInfoForTuning {
            trunk_num_channels: 128,
            model_version: 15,
            ..ModelInfoForTuning::default()
        };
        assert_eq!(
            default_file_name("NVIDIA GeForce RTX 4070 Ti", 19, 19, &info),
            "tune13_gpuNVIDIAGeForceRTX4070Ti_x19_y19_c128_mv15.txt"
        );
    }

    #[test]
    fn auto_passes_over_opencl_with_only_cpus() {
        let (cpu, gpu) = (ffi::CL_DEVICE_TYPE_CPU, ffi::CL_DEVICE_TYPE_GPU);
        assert!(only_cpus(&[cpu]));
        assert!(only_cpus(&[cpu, cpu]));
        assert!(!only_cpus(&[cpu, gpu]));
        assert!(!only_cpus(&[gpu]));
        assert!(!only_cpus(&[]), "no device is the start's own error");
    }

    #[test]
    fn tensor_cores_for_1x1_need_those_for_the_batched_multiply() {
        let log: LogSink = Arc::new(|_: &str| {});
        let mut tune = OpenCLTuneParams {
            can_use_fp16_storage: true,
            can_use_fp16_tensor_cores: false,
            can_use_fp16_tensor_cores_for_1x1: true,
            should_use_fp16_storage: true,
            should_use_fp16_tensor_cores: false,
            should_use_fp16_tensor_cores_for_1x1: true,
            ..OpenCLTuneParams::default()
        };
        for mode in [Some(true), None] {
            let (storage, _, tensor_cores, for_1x1) = fp16_paths(mode, &tune, &log);
            assert_eq!((storage, tensor_cores, for_1x1), (true, false, false));
        }
        tune.can_use_fp16_tensor_cores = true;
        tune.should_use_fp16_tensor_cores = true;
        for mode in [Some(true), None] {
            let (_, _, tensor_cores, for_1x1) = fp16_paths(mode, &tune, &log);
            assert_eq!((tensor_cores, for_1x1), (true, true));
        }
    }

    #[test]
    fn transposes_round_trip() {
        let (n, xy, c) = (2, 3, 4);
        let nhwc: Vec<f32> = (0..n * xy * c).map(|i| i as f32).collect();
        let mut nchw = vec![0.0; nhwc.len()];
        nhwc_to_nchw(&nhwc, &mut nchw, xy, c);
        assert_eq!(nchw[1], nhwc[c]);
        let mut back = vec![0.0; nhwc.len()];
        nchw_to_nhwc(&nchw, &mut back, xy, c);
        assert_eq!(back, nhwc);
    }
}
