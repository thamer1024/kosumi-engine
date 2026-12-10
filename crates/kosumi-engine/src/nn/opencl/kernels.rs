//! The OpenCL kernel sources, KataGo 1.18.1 `cpp/neuralnet/openclkernels.cpp`. Each file in
//! `kernels/` is the string KataGo builds at run time, written by
//! `tools/extract_opencl_kernels.py` from KataGo's sources: KataGo's own kernels (MIT), and the
//! matrix multiplies of CLBlast (`cpp/external/clblast`, Apache 2.0, as modified by KataGo) and
//! KataGo's tensor-core kernels (`hgemm_wmma*.opencl`). See THIRD_PARTY_NOTICES.md.

/// KataGo `OpenCLKernels::fp16StorageDefine`.
pub(crate) const FP16_STORAGE_DEFINE: &str = " -DPRECISION_STORAGE=16";
/// KataGo `OpenCLKernels::fp16ComputeDefine`.
pub(crate) const FP16_COMPUTE_DEFINE: &str = " -DPRECISION=16";
/// KataGo `OpenCLKernels::actIdenDefine`.
pub(crate) const ACT_IDEN_DEFINE: &str = " -DACTIVATION=0";
/// KataGo `OpenCLKernels::actReluDefine`.
pub(crate) const ACT_RELU_DEFINE: &str = " -DACTIVATION=1";
/// KataGo `OpenCLKernels::actMishDefine`.
pub(crate) const ACT_MISH_DEFINE: &str = " -DACTIVATION=2";
/// KataGo `OpenCLKernels::actMishScale8Define`.
pub(crate) const ACT_MISH_SCALE8_DEFINE: &str = " -DACTIVATION=12";
/// KataGo `OpenCLKernels::actSiluDefine`.
pub(crate) const ACT_SILU_DEFINE: &str = " -DACTIVATION=3";

macro_rules! kernels {
    ($($name:ident = $file:literal;)*) => {$(
        #[doc = concat!("KataGo `OpenCLKernels::", $file, "`.")]
        pub(crate) const $name: &str = include_str!(concat!("kernels/", $file, ".cl"));
    )*};
}

kernels! {
    CONV2D_NCHW = "conv2dNCHW";
    WINOGRAD_TRANSFORM_NCHW = "winogradTransformNCHW";
    WINOGRAD_BN_ACT_TRANSFORM_NCHW = "winogradBNActTransformNCHW";
    WINOGRAD_UNTRANSFORM_NCHW = "winogradUntransformNCHW";
    SCALE_BIAS_MASK_ACT_NCHW = "scaleBiasMaskActNCHW";
    ADD_POINT_WISE = "addPointWise";
    SUM_CHANNELS_NCHW = "sumChannelsNCHW";
    G_POOL_CHANNELS_NCHW_MASK = "gPoolChannelsNCHWMask";
    VALUE_HEAD_POOL_CHANNELS_NCHW = "valueHeadPoolChannelsNCHW";
    ADD_CHANNEL_BIASES_NCHW = "addChannelBiasesNCHW";
    ADD_C_BIASES_NC_ACT = "addCBiasesNCAct";
    EXTRACT_CHANNEL0_NCHW = "extractChannel0NCHW";
    TRANSFORMER_RMS_NORM = "transformerRMSNorm";
    TRANSFORMER_SPATIAL_RMS_NORM_SUM_SQ = "transformerSpatialRMSNormSumSq";
    TRANSFORMER_SPATIAL_RMS_NORM_REDUCE = "transformerSpatialRMSNormReduce";
    TRANSFORMER_SPATIAL_RMS_NORM_APPLY = "transformerSpatialRMSNormApply";
    TRANSFORMER_APPLY_ROPE = "transformerApplyRoPE";
    TRANSFORMER_SCALED_DOT_PRODUCT_ATTENTION = "transformerScaledDotProductAttention";
    TRANSFORMER_SCALED_DOT_PRODUCT_ATTENTION_NAIVE = "transformerScaledDotProductAttentionNaive";
    TRANSFORMER_SWIGLU = "transformerSwiGLU";
    XGEMM_DIRECT = "xgemmDirect";
    XGEMM = "xgemm";
    HGEMM_WMMA = "hgemmWmma";
    HGEMM_WMMA_NCHW = "hgemmWmmaNCHW";
}
