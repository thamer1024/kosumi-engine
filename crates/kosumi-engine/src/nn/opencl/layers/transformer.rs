//! The transformer layers and the RMS norms on OpenCL, KataGo 1.18.1
//! `cpp/neuralnet/openclbackend.cpp` from `TransformerRMSNormLayer` to `TransformerFFNBlock`.

use super::{
    BlockBufs, ConvWorkspaceEltsNeeded, Result, ScratchBuffers, add_point_wise, checked_total_elts,
    create_read_only_buffer,
};
use crate::nn::backend::BackendError;
use crate::nn::compute::transformer::RopeTables;
use crate::nn::desc::{
    Activation, MatMulLayerDesc, RmsNormLayerDesc, Rope, TransformerAttentionDesc,
    TransformerFfnDesc, TransformerRmsNormDesc,
};
use crate::nn::opencl::ComputeHandleInternal;
use crate::nn::opencl::ffi::ClMem;
use crate::nn::opencl::helpers::{
    self, Kernel, Mem, Program, check_err, compile_program, enqueue, power_of_2ify, set_args,
};
use crate::nn::opencl::kernels as k;

/// KataGo `TransformerRMSNormLayer`: the RMS norm inside transformer blocks, a weight and no
/// bias.
pub(super) struct TransformerRmsNormLayer {
    num_channels: i32,
    epsilon: f32,
    padded_nn_xy_len: i32,
    weight_buf: Mem,
    /// TransformerRMSNorm has no bias; the shared kernel takes a per-channel beta, so pass zeros.
    zero_beta_buf: Mem,
}

impl TransformerRmsNormLayer {
    /// KataGo `TransformerRMSNormLayer::TransformerRMSNormLayer`.
    fn new(h: &ComputeHandleInternal, desc: &TransformerRmsNormDesc) -> Result<Self> {
        assert_eq!(desc.weight.len(), desc.num_channels as usize);
        let mut weight = desc.weight.clone();
        let use_fp16 = false; // Keep weights in FP32
        let mut zero_beta = vec![0.0f32; desc.num_channels as usize];
        Ok(Self {
            num_channels: desc.num_channels,
            epsilon: desc.epsilon,
            padded_nn_xy_len: h.padded_nn_xy_len,
            weight_buf: create_read_only_buffer(h, &mut weight, use_fp16)?,
            zero_beta_buf: create_read_only_buffer(h, &mut zero_beta, use_fp16)?,
        })
    }

    /// KataGo `TransformerRMSNormLayer::apply`.
    fn apply(
        &self,
        h: &ComputeHandleInternal,
        batch_size: i32,
        input: ClMem,
        output: ClMem,
        mask: ClMem,
    ) -> Result<()> {
        enqueue_rms_norm(
            h,
            batch_size,
            (input, output, mask),
            (&self.weight_buf, &self.zero_beta_buf),
            self.num_channels,
            self.padded_nn_xy_len,
            self.epsilon,
            "TransformerRMSNorm",
        )
    }
}

/// The `transformerRMSNorm` kernel launch shared by KataGo `TransformerRMSNormLayer::apply` and
/// the non-spatial branch of `RMSNormLayer::apply`.
#[expect(clippy::too_many_arguments, reason = "as KataGo's kernel")]
fn enqueue_rms_norm(
    h: &ComputeHandleInternal,
    batch_size: i32,
    (input, output, mask): (ClMem, ClMem, ClMem),
    (gamma, beta): (&Mem, &Mem),
    num_channels: i32,
    padded_nn_xy_len: i32,
    epsilon: f32,
    what: &str,
) -> Result<()> {
    let kernel = h.transformer_rms_norm.0;
    set_args!(kernel;
        input, output, gamma.0, beta.0, mask, batch_size, num_channels, padded_nn_xy_len,
        epsilon);
    let wg_c_size = h.tune_params.transformer_rms_norm.WG_C_SIZE as usize;
    let wg_xy_size = h.tune_params.transformer_rms_norm.WG_XY_SIZE as usize;
    let num_xy_groups = (padded_nn_xy_len as usize).div_ceil(wg_xy_size);
    let global = [wg_c_size * wg_xy_size * num_xy_groups, batch_size as usize];
    let local = [wg_c_size * wg_xy_size, 1];
    check_err(
        enqueue(h.command_queue, kernel, &global, Some(&local), None),
        what,
    )
}

/// KataGo's `ACTIVATION_*` value, `cpp/neuralnet/activations.h`.
fn activation_code(a: Activation) -> i32 {
    match a {
        Activation::Identity => 0,
        Activation::Relu => 1,
        Activation::Mish => 2,
        Activation::Silu => 3,
        Activation::MishScale8 => 12,
    }
}

/// KataGo `RMSNormLayer`: the RMS norm at a trunk's tip, with its activation.
pub(super) struct RmsNormLayer {
    num_channels: i32,
    epsilon: f32,
    spatial: bool,
    padded_nn_xy_len: i32,
    activation: Activation,
    gamma_buf: Mem,
    beta_buf: Mem,
    act_ones_buf: Option<Mem>,
    act_zeros_buf: Option<Mem>,
    /// Spatial RMSNorm precomputed sizing
    sizing: helpers::SpatialRmsNormSizing,
}

impl RmsNormLayer {
    /// KataGo `RMSNormLayer::RMSNormLayer`.
    pub(super) fn new(
        h: &ComputeHandleInternal,
        desc: &RmsNormLayerDesc,
        activation: Activation,
    ) -> Result<Self> {
        let n = desc.num_channels as usize;
        assert_eq!(desc.gamma.len(), n);
        assert_eq!(desc.beta.len(), n);
        let mut gamma = desc.gamma.clone();
        let mut beta = desc.beta.clone();
        let use_fp16 = false;
        let gamma_buf = create_read_only_buffer(h, &mut gamma, use_fp16)?;
        let beta_buf = create_read_only_buffer(h, &mut beta, use_fp16)?;
        let sizing = if desc.spatial {
            let tile_size = h.tune_params.spatial_rms_norm.TILE_SIZE;
            let chw_size = desc.num_channels * h.padded_nn_xy_len;
            helpers::compute_spatial_rms_norm_sizing(tile_size, chw_size)
        } else {
            helpers::SpatialRmsNormSizing {
                num_chw_workgroups: 0,
                tiles_per_group_pass1: 0,
                tiles_per_group_pass2: 0,
            }
        };
        let (act_ones_buf, act_zeros_buf) = match activation {
            Activation::Identity => (None, None),
            Activation::Silu => {
                let mut ones = vec![1.0f32; n];
                let mut zeros = vec![0.0f32; n];
                let use_fp16_act = h.using_fp16_storage;
                (
                    Some(create_read_only_buffer(h, &mut ones, use_fp16_act)?),
                    Some(create_read_only_buffer(h, &mut zeros, use_fp16_act)?),
                )
            }
            other => {
                return Err(BackendError(format!(
                    "RMSNormLayer: Unsupported activation: {}",
                    activation_code(other)
                )));
            }
        };
        Ok(Self {
            num_channels: desc.num_channels,
            epsilon: desc.epsilon,
            spatial: desc.spatial,
            padded_nn_xy_len: h.padded_nn_xy_len,
            activation,
            gamma_buf,
            beta_buf,
            act_ones_buf,
            act_zeros_buf,
            sizing,
        })
    }

    /// KataGo `RMSNormLayer::requiredConvWorkspaceElts`: scratch space for the spatial RMS
    /// norm's reduction, the partial sums in the first workspace and the final sums in the
    /// second. Both are float buffers reinterpreted from the (possibly FP16) workspace, so element
    /// counts are scaled by 2 when FP16 storage is in use.
    pub(super) fn required_conv_workspace_elts(
        &self,
        h: &ComputeHandleInternal,
        max_batch_size: usize,
    ) -> ConvWorkspaceEltsNeeded {
        if !self.spatial {
            return ConvWorkspaceEltsNeeded::default();
        }
        let float_to_elt_scale = if h.using_fp16_storage { 2 } else { 1 };
        let partial_sums_floats = max_batch_size * self.sizing.num_chw_workgroups as usize;
        let final_sum_floats = max_batch_size;
        ConvWorkspaceEltsNeeded {
            size1: partial_sums_floats * float_to_elt_scale,
            size2: final_sum_floats * float_to_elt_scale,
        }
    }

    /// KataGo `RMSNormLayer::apply`.
    pub(super) fn apply(
        &self,
        h: &ComputeHandleInternal,
        batch_size: i32,
        input: ClMem,
        output: ClMem,
        b: BlockBufs,
    ) -> Result<()> {
        if self.spatial {
            self.apply_spatial(h, batch_size, input, output, b)?;
        } else {
            // Non-spatial per-channel RMSNorm: normalize per position across channels, then
            // apply gamma+beta, both indexed by channel.
            enqueue_rms_norm(
                h,
                batch_size,
                (input, output, b.mask),
                (&self.gamma_buf, &self.beta_buf),
                self.num_channels,
                self.padded_nn_xy_len,
                self.epsilon,
                "RMSNorm",
            )?;
        }
        // Apply activation in-place on output if needed
        if let (Activation::Silu, Some(ones), Some(zeros)) =
            (self.activation, &self.act_ones_buf, &self.act_zeros_buf)
        {
            let kernel = h.scale_bias_mask_silu.0;
            set_args!(kernel;
                output, output, ones.0, zeros.0, b.mask, batch_size, self.num_channels,
                self.padded_nn_xy_len);
            let global = [
                power_of_2ify(self.padded_nn_xy_len as usize),
                power_of_2ify(self.num_channels as usize),
            ];
            check_err(
                enqueue(h.command_queue, kernel, &global, None, None),
                "RMSNormSiLU",
            )?;
        }
        Ok(())
    }

    /// The spatial branch of KataGo `RMSNormLayer::apply`: the deterministic three-kernel
    /// approach, with the first workspace for the partial sums and the second for the final sum.
    fn apply_spatial(
        &self,
        h: &ComputeHandleInternal,
        batch_size: i32,
        input: ClMem,
        output: ClMem,
        b: BlockBufs,
    ) -> Result<()> {
        let tile_size = h.tune_params.spatial_rms_norm.TILE_SIZE;
        let (ws1, ws2) = b.ws;
        // Pass 1: SumSq
        check_err(
            helpers::do_spatial_rms_norm_sum_sq(
                h.transformer_spatial_rms_norm_sum_sq.0,
                h.command_queue,
                batch_size,
                self.num_channels,
                self.padded_nn_xy_len,
                tile_size,
                self.sizing.tiles_per_group_pass1,
                self.sizing.num_chw_workgroups,
                input,
                b.mask,
                ws1,
                None,
            ),
            "SpatialRMSNormSumSq",
        )?;
        // Pass 2: Reduce partial sums to final sum
        check_err(
            helpers::do_spatial_rms_norm_reduce(
                h.transformer_spatial_rms_norm_reduce.0,
                h.command_queue,
                batch_size,
                self.sizing.num_chw_workgroups,
                tile_size,
                self.sizing.tiles_per_group_pass2,
                ws1,
                ws2,
                None,
            ),
            "SpatialRMSNormReduce",
        )?;
        // Apply normalization
        check_err(
            helpers::do_spatial_rms_norm_apply(
                h.transformer_spatial_rms_norm_apply.0,
                h.command_queue,
                &h.tune_params,
                batch_size,
                self.num_channels,
                self.padded_nn_xy_len,
                self.epsilon,
                input,
                output,
                self.gamma_buf.0,
                self.beta_buf.0,
                b.mask,
                b.mask_sum,
                ws2,
                None,
            ),
            "SpatialRMSNormApply",
        )
    }
}

/// KataGo `TransformerMatMulLayer`: a per-position linear projection, the same as a 1x1
/// convolution.
struct TransformerMatMulLayer {
    in_channels: i32,
    out_channels: i32,
    padded_nn_xy_len: i32,
    using_hgemm_wmma_nhcw: bool,
    filter: Mem,
}

impl TransformerMatMulLayer {
    /// KataGo `TransformerMatMulLayer::TransformerMatMulLayer`.
    fn new(h: &ComputeHandleInternal, desc: &MatMulLayerDesc) -> Result<Self> {
        let (ic, oc) = (desc.in_channels, desc.out_channels);
        assert_eq!(desc.weights.len(), (ic * oc) as usize);
        // MatMulLayerDesc weights are (inC, outC): weights[ic * outC + oc]
        // This is already the correct layout for XGemmDirect (K * N col-major with K=inC, N=outC)
        let mut weights = desc.weights.clone();
        let use_fp16 = h.using_fp16_storage;
        let filter = create_read_only_buffer(h, &mut weights, use_fp16)?;
        let mut using_hgemm_wmma_nhcw = false;
        if h.using_fp16_tensor_cores_for_1x1 {
            let d = h.get_hgemm_wmma_nchw_required_c_divisor();
            if ic % d == 0 && oc % d == 0 {
                using_hgemm_wmma_nhcw = true;
            }
        }
        Ok(Self {
            in_channels: ic,
            out_channels: oc,
            padded_nn_xy_len: h.padded_nn_xy_len,
            using_hgemm_wmma_nhcw,
            filter,
        })
    }

    /// KataGo `TransformerMatMulLayer::apply`: input NCHW -> output NCHW,
    /// `output[n,oc,xy] = sum_ic input[n,ic,xy] * weight[ic,oc]`.
    fn apply(
        &self,
        h: &ComputeHandleInternal,
        batch_size: i32,
        input: ClMem,
        output: ClMem,
    ) -> Result<()> {
        if self.using_hgemm_wmma_nhcw {
            // Input is already padded to paddedNNXYLen which satisfies WMMA alignment
            let kernel = h
                .hgemm_wmma_nchw
                .as_ref()
                .map_or(std::ptr::null_mut(), |k| k.0);
            return check_err(
                helpers::do_hgemm_wmma_nchw_icoc(
                    kernel,
                    h.command_queue,
                    &h.tune_params,
                    batch_size,
                    self.in_channels,
                    self.padded_nn_xy_len,
                    self.out_channels,
                    input,
                    self.filter.0,
                    output,
                    None,
                ),
                "TransformerMatMulHGemm",
            );
        }
        let filter_stride = 0; // Reuse same filter for all batch elements
        let input_stride = self.padded_nn_xy_len * self.in_channels;
        let output_stride = self.padded_nn_xy_len * self.out_channels;
        check_err(
            helpers::do_strided_batched_xgemm_direct_km_kn_nm(
                h.xgemm_direct_strided_batched_nn.0,
                h.command_queue,
                &h.tune_params,
                self.padded_nn_xy_len,
                self.out_channels,
                self.in_channels,
                input_stride,
                filter_stride,
                output_stride,
                input,
                self.filter.0,
                output,
                batch_size,
                None,
            ),
            "TransformerMatMul",
        )
    }
}

/// KataGo `TransformerAttentionKernelSet`: the attention program, compiled once per handle for
/// its head dims, tiled or naive as the tuning says.
pub(crate) struct TransformerAttentionKernelSet {
    _program: Program,
    kernel: Kernel,
    /// workgroup size for dim 0 (tiled mode)
    attn_block_q: i32,
    use_tiled: bool,
    pub(crate) head_dim: i32,
    pub(crate) v_head_dim: i32,
}

impl TransformerAttentionKernelSet {
    /// KataGo `TransformerAttentionKernelSet::TransformerAttentionKernelSet`.
    pub(crate) fn new(h: &ComputeHandleInternal, head_dim: i32, v_head_dim: i32) -> Result<Self> {
        let t = &h.tune_params.transformer;
        let use_tiled = t.USE_TILED_ATTN != 0;
        let mut opts = h.get_fp16_compile_options();
        opts += &format!(" -DATTN_HEAD_DIM={head_dim}");
        opts += &format!(" -DATTN_V_HEAD_DIM={v_head_dim}");
        let devices = [h.device_id];
        let (program, kernel_name) = if use_tiled {
            opts += &format!(" -DATTN_BLOCK_Q={}", t.ATTN_BLOCK_Q);
            opts += &format!(" -DATTN_BLOCK_KV={}", t.ATTN_BLOCK_KV);
            opts += &format!(" -DQ_PER_THREAD={}", t.Q_PER_THREAD);
            let p = compile_program(
                "transformerAttentionProgram",
                h.cl_context,
                &devices,
                k::TRANSFORMER_SCALED_DOT_PRODUCT_ATTENTION,
                &opts,
            )?;
            (p, "scaledDotProductAttention")
        } else {
            let p = compile_program(
                "transformerAttentionNaiveProgram",
                h.cl_context,
                &devices,
                k::TRANSFORMER_SCALED_DOT_PRODUCT_ATTENTION_NAIVE,
                &opts,
            )?;
            (p, "scaledDotProductAttentionNaive")
        };
        let kernel = Kernel::new(&program, kernel_name)?;
        Ok(Self {
            _program: program,
            kernel,
            attn_block_q: t.ATTN_BLOCK_Q,
            use_tiled,
            head_dim,
            v_head_dim,
        })
    }
}

/// KataGo `TransformerAttentionBlock`, with the residual added to the trunk.
pub(super) struct TransformerAttentionBlock {
    num_heads: i32,
    num_kv_heads: i32,
    q_head_dim: i32,
    v_head_dim: i32,
    learnable_rope: bool,
    padded_nn_xy_len: i32,
    /// = numHeads * qHeadDim (or whatever c_main is)
    in_channels: i32,
    pre_ln: TransformerRmsNormLayer,
    q_proj: TransformerMatMulLayer,
    k_proj: TransformerMatMulLayer,
    v_proj: TransformerMatMulLayer,
    out_proj: TransformerMatMulLayer,
    /// RoPE's cos and sin tables, when the block uses RoPE.
    rope_tables: Option<(Mem, Mem)>,
    rope_num_pairs: i32,
}

/// KataGo `TransformerAttentionDesc::computeRopeCosSin`: the tables of [`RopeTables`] with each
/// row of positions padded to `padded_nn_xy_len` with zeros.
fn compute_rope_cos_sin(
    desc: &TransformerAttentionDesc,
    nn_x_len: usize,
    nn_y_len: usize,
    padded_nn_xy_len: usize,
) -> (Vec<f32>, Vec<f32>) {
    let num_pairs = (desc.q_head_dim / 2) as usize;
    let t = RopeTables::new(
        &desc.rope,
        num_pairs,
        desc.q_head_dim as usize,
        nn_x_len,
        nn_y_len,
    );
    let seq = nn_x_len * nn_y_len;
    let pad = |v: &[f32]| {
        let mut out = vec![0.0f32; v.len() / seq * padded_nn_xy_len];
        for (dst, src) in out
            .chunks_exact_mut(padded_nn_xy_len)
            .zip(v.chunks_exact(seq))
        {
            dst[..seq].copy_from_slice(src);
        }
        out
    };
    (pad(&t.cos), pad(&t.sin))
}

impl TransformerAttentionBlock {
    /// KataGo `TransformerAttentionBlock::TransformerAttentionBlock`.
    pub(super) fn new(h: &ComputeHandleInternal, desc: &TransformerAttentionDesc) -> Result<Self> {
        let pre_ln = TransformerRmsNormLayer::new(h, &desc.pre_ln)?;
        let q_proj = TransformerMatMulLayer::new(h, &desc.q_proj)?;
        let k_proj = TransformerMatMulLayer::new(h, &desc.k_proj)?;
        let v_proj = TransformerMatMulLayer::new(h, &desc.v_proj)?;
        let out_proj = TransformerMatMulLayer::new(h, &desc.out_proj)?;
        h.get_or_create_attn_kernels(desc.q_head_dim, desc.v_head_dim)?;
        let (rope_tables, rope_num_pairs) = if matches!(desc.rope, Rope::None) {
            (None, 0)
        } else {
            let (mut cos, mut sin) = compute_rope_cos_sin(
                desc,
                h.nn_x_len as usize,
                h.nn_y_len as usize,
                h.padded_nn_xy_len as usize,
            );
            let use_fp16 = false;
            let tables = (
                create_read_only_buffer(h, &mut cos, use_fp16)?,
                create_read_only_buffer(h, &mut sin, use_fp16)?,
            );
            (Some(tables), desc.q_head_dim / 2)
        };
        Ok(Self {
            num_heads: desc.num_heads,
            num_kv_heads: desc.num_kv_heads,
            q_head_dim: desc.q_head_dim,
            v_head_dim: desc.v_head_dim,
            learnable_rope: matches!(desc.rope, Rope::Learnable(_)),
            padded_nn_xy_len: h.padded_nn_xy_len,
            in_channels: desc.q_proj.in_channels,
            pre_ln,
            q_proj,
            k_proj,
            v_proj,
            out_proj,
            rope_tables,
            rope_num_pairs,
        })
    }

    /// KataGo `TransformerAttentionBlock::apply`.
    pub(super) fn apply(
        &self,
        h: &ComputeHandleInternal,
        scratch: &ScratchBuffers,
        batch_size: i32,
        b: BlockBufs,
    ) -> Result<()> {
        let seq_len = self.padded_nn_xy_len;
        let q_total_dim = self.num_heads * self.q_head_dim;
        let k_total_dim = self.num_kv_heads * self.q_head_dim;
        let v_total_dim = self.num_kv_heads * self.v_head_dim;

        // Step 1: RMSNorm
        // preLN: trunk -> trunkScratch (normalized)
        self.pre_ln
            .apply(h, batch_size, b.trunk, b.trunk_scratch, b.mask)?;

        // Step 2: Q/K/V projections using tuned xgemm (same as 1x1 conv)
        let q_buf = scratch.take(scratch.get_buf_size_xy(q_total_dim))?;
        let k_buf = scratch.take(scratch.get_buf_size_xy(k_total_dim))?;
        let v_buf = scratch.take(scratch.get_buf_size_xy(v_total_dim))?;
        self.q_proj
            .apply(h, batch_size, b.trunk_scratch, q_buf.buf())?;
        self.k_proj
            .apply(h, batch_size, b.trunk_scratch, k_buf.buf())?;
        self.v_proj
            .apply(h, batch_size, b.trunk_scratch, v_buf.buf())?;

        // Step 3: Apply RoPE to Q and K
        if let Some((cos, sin)) = &self.rope_tables {
            let learnable_int = i32::from(self.learnable_rope);
            // Q is (N, numHeads*qHeadDim, HW), reshape as (N*numHeads, qHeadDim, HW); then K.
            for (buf, heads, what) in [
                (q_buf.buf(), self.num_heads, "RoPE_Q"),
                (k_buf.buf(), self.num_kv_heads, "RoPE_K"),
            ] {
                let kernel = h.transformer_apply_rope.0;
                set_args!(kernel;
                    buf, cos.0, sin.0, batch_size, heads, self.num_kv_heads, self.q_head_dim,
                    seq_len, self.rope_num_pairs, learnable_int);
                let global = [
                    power_of_2ify(seq_len as usize),
                    power_of_2ify(self.rope_num_pairs as usize),
                    power_of_2ify((batch_size * heads) as usize),
                ];
                check_err(enqueue(h.command_queue, kernel, &global, None, None), what)?;
            }
        }

        // Step 4: Scaled dot product attention
        // Q: (N*numHeads, qHeadDim, seqLen), K: (N*numKVHeads, qHeadDim, seqLen),
        // V: (N*numKVHeads, vHeadDim, seqLen). Output: (N*numHeads, vHeadDim, seqLen)
        let attn_out = scratch.take(scratch.get_buf_size_xy(self.num_heads * self.v_head_dim))?;
        self.attention(
            h,
            batch_size,
            (q_buf.buf(), k_buf.buf(), v_buf.buf()),
            attn_out.buf(),
            b.mask,
        )?;

        // Step 5: Output projection: attnOut (N, numHeads*vHeadDim, H, W) -> trunkScratch (N, C, H, W)
        self.out_proj
            .apply(h, batch_size, attn_out.buf(), b.trunk_scratch)?;

        // Step 6: Add residual: trunk += trunkScratch
        add_point_wise(
            h,
            b.trunk,
            b.trunk_scratch,
            checked_total_elts(
                batch_size,
                self.in_channels,
                self.padded_nn_xy_len,
                "OpenCL addPointWise",
            )?,
        )
    }

    /// Step 4 of KataGo `TransformerAttentionBlock::apply`.
    fn attention(
        &self,
        h: &ComputeHandleInternal,
        batch_size: i32,
        (q, k, v): (ClMem, ClMem, ClMem),
        out: ClMem,
        mask: ClMem,
    ) -> Result<()> {
        let set = h.get_or_create_attn_kernels(self.q_head_dim, self.v_head_dim)?;
        let kernel = set.kernel.0;
        let seq_len = self.padded_nn_xy_len;
        let scale = 1.0f32 / (self.q_head_dim as f32).sqrt();
        set_args!(kernel; q, k, v, out, mask, seq_len, self.num_heads, self.num_kv_heads, scale);
        let heads = (batch_size * self.num_heads) as usize;
        if set.use_tiled {
            let block_q = set.attn_block_q as usize;
            let q_per_thread = h.tune_params.transformer.Q_PER_THREAD as usize;
            let total_q_per_wg = block_q * q_per_thread;
            let num_q_groups = (seq_len as usize).div_ceil(total_q_per_wg);
            let global = [num_q_groups * block_q, heads];
            let local = [block_q, 1];
            check_err(
                enqueue(h.command_queue, kernel, &global, Some(&local), None),
                "Attention",
            )
        } else {
            let global = [power_of_2ify(seq_len as usize), heads];
            check_err(
                enqueue(h.command_queue, kernel, &global, None, None),
                "Attention",
            )
        }
    }
}

/// KataGo `TransformerFFNBlock`, SwiGLU only as in KataGo's OpenCL backend.
pub(super) struct TransformerFfnBlock {
    num_channels: i32,
    ffn_channels: i32,
    padded_nn_xy_len: i32,
    pre_ln: TransformerRmsNormLayer,
    linear1: TransformerMatMulLayer,
    linear_gate: TransformerMatMulLayer,
    linear2: TransformerMatMulLayer,
}

impl TransformerFfnBlock {
    /// KataGo `TransformerFFNBlock::TransformerFFNBlock`.
    pub(super) fn new(h: &ComputeHandleInternal, desc: &TransformerFfnDesc) -> Result<Self> {
        let pre_ln = TransformerRmsNormLayer::new(h, &desc.pre_ln)?;
        let linear1 = TransformerMatMulLayer::new(h, &desc.linear1)?;
        let linear2 = TransformerMatMulLayer::new(h, &desc.linear2)?;
        let Some(gate) = &desc.linear_gate else {
            return Err(BackendError(
                "Non-SwiGLU transformer FFN is not yet supported in OpenCL backend".to_owned(),
            ));
        };
        Ok(Self {
            num_channels: desc.num_channels,
            ffn_channels: desc.ffn_channels,
            padded_nn_xy_len: h.padded_nn_xy_len,
            pre_ln,
            linear1,
            linear_gate: TransformerMatMulLayer::new(h, gate)?,
            linear2,
        })
    }

    /// KataGo `TransformerFFNBlock::apply`.
    pub(super) fn apply(
        &self,
        h: &ComputeHandleInternal,
        scratch: &ScratchBuffers,
        batch_size: i32,
        b: BlockBufs,
    ) -> Result<()> {
        // Step 1: RMSNorm
        self.pre_ln
            .apply(h, batch_size, b.trunk, b.trunk_scratch, b.mask)?;

        // Step 2: linear1 projection -> ffn buffer
        let ffn_buf = scratch.take(scratch.get_buf_size_xy(self.ffn_channels))?;
        self.linear1
            .apply(h, batch_size, b.trunk_scratch, ffn_buf.buf())?;

        // Step 2b: gate projection
        let gate_buf = scratch.take(scratch.get_buf_size_xy(self.ffn_channels))?;
        self.linear_gate
            .apply(h, batch_size, b.trunk_scratch, gate_buf.buf())?;

        // Step 3: SwiGLU: output = SiLU(linear1) * gate (no mask needed, inputs already masked)
        let total_size = checked_total_elts(
            batch_size,
            self.ffn_channels,
            self.padded_nn_xy_len,
            "OpenCL SwiGLU",
        )?;
        check_err(
            helpers::do_swiglu(
                h.transformer_swiglu.0,
                h.command_queue,
                &h.tune_params,
                ffn_buf.buf(),
                gate_buf.buf(),
                ffn_buf.buf(),
                total_size,
                None,
            ),
            "SwiGLU",
        )?;

        // Step 4: linear2 projection: ffnBuf (N, ffnC, H, W) -> trunkScratch (N, C, H, W)
        self.linear2
            .apply(h, batch_size, ffn_buf.buf(), b.trunk_scratch)?;

        // Step 5: Add residual
        add_point_wise(
            h,
            b.trunk,
            b.trunk_scratch,
            checked_total_elts(
                batch_size,
                self.num_channels,
                self.padded_nn_xy_len,
                "OpenCL addPointWise",
            )?,
        )
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::desc::Rope;

    fn desc_with(rope: Rope, q_head_dim: i32, num_kv_heads: i32) -> TransformerAttentionDesc {
        let norm = TransformerRmsNormDesc {
            name: String::new(),
            num_channels: 1,
            epsilon: 1e-6,
            weight: vec![1.0],
        };
        let mat = MatMulLayerDesc {
            name: String::new(),
            in_channels: 1,
            out_channels: 1,
            weights: vec![1.0],
        };
        TransformerAttentionDesc {
            name: String::new(),
            num_heads: num_kv_heads,
            num_kv_heads,
            q_head_dim,
            v_head_dim: q_head_dim,
            rope,
            pre_ln: norm,
            q_proj: mat.clone(),
            k_proj: mat.clone(),
            v_proj: mat.clone(),
            out_proj: mat,
        }
    }

    #[test]
    fn rope_tables_are_padded_per_row_like_katago() {
        // KataGo: idx = p * paddedNNXYLen + y * nnXLen + x, zero past the board.
        let (x_len, y_len, padded) = (3, 2, 8);
        let d = desc_with(Rope::Fixed(100.0), 4, 1);
        let (cos, sin) = compute_rope_cos_sin(&d, x_len, y_len, padded);
        let num_pairs = 2;
        assert_eq!(cos.len(), num_pairs * padded);
        let dim_half = 2.0f32;
        for p in 0..num_pairs {
            for y in 0..y_len {
                for x in 0..x_len {
                    let (pos, p_adj) = if p < 1 { (y, p) } else { (x, p - 1) };
                    let freq = 1.0 / 100.0f32.powf((2 * p_adj) as f32 / dim_half);
                    let angle = pos as f32 * freq;
                    let idx = p * padded + y * x_len + x;
                    assert_eq!(cos[idx], angle.cos());
                    assert_eq!(sin[idx], angle.sin());
                }
            }
            assert!(
                cos[p * padded + 6..(p + 1) * padded]
                    .iter()
                    .all(|&v| v == 0.0)
            );
        }
    }

    #[test]
    fn learnable_rope_tables_have_one_row_per_head_and_pair() {
        let (x_len, y_len, padded) = (2, 2, 5);
        let freqs = vec![0.5, 0.25, 1.0, 2.0, -0.5, 0.75, 0.1, 0.2];
        let d = desc_with(Rope::Learnable(freqs.clone()), 4, 2);
        let (cos, _) = compute_rope_cos_sin(&d, x_len, y_len, padded);
        assert_eq!(cos.len(), 2 * 2 * padded);
        for (row, f) in freqs.as_chunks::<2>().0.iter().enumerate() {
            for y in 0..y_len {
                for x in 0..x_len {
                    let angle = x as f32 * f[0] + y as f32 * f[1];
                    assert_eq!(cos[row * padded + y * x_len + x], angle.cos());
                }
            }
            assert_eq!(cos[row * padded + 4], 0.0);
        }
    }
}
