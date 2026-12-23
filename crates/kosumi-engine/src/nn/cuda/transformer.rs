//! The transformer layers of KataGo 1.19.0's CUDA backend (`cpp/neuralnet/cudaandrocmbackend.inc`,
//! the `KATAGO_GPU_CUDA` path built without `KATAGO_CUDA_HAS_SDPA` and
//! `USE_CUTLASS_FUSED_FFN`): `applySharedInputStridedMatMuls`, `TransformerRMSNormLayer`,
//! `RMSNormLayer`, `TransformerAttentionBlock` and `TransformerFFNBlock`.

use cudarc::cublas::sys::{cublasOperation_t, cublasSgemmStridedBatched};

use super::blas::{self, HALF_ONE, HALF_ZERO};
use super::helpers::{
    self as hp, ACTIVATION_IDENTITY, ACTIVATION_MISH, ACTIVATION_RELU, ACTIVATION_SILU,
    AttentionArgs, CUDA_SPATIAL_RMSNORM_SUMSQ_STRIDE, DevPtr, RmsNormBufs, RmsNormShape, RopeShape,
};
use super::layers::{CudaHandles, DevBuf, MatMulLayer, ScratchBuffers};
use crate::nn::backend::BackendError;
use crate::nn::backend::err;
use crate::nn::compute::transformer::RopeTables;
use crate::nn::desc::{
    RmsNormLayerDesc, Rope, TransformerAttentionDesc, TransformerFfnDesc, TransformerRmsNormDesc,
};
use crate::nn::tensor_limits::MAX_ELEMENTS_INT32_INDEXED;

type Result<T> = std::result::Result<T, BackendError>;

/// The bytes of one element of the buffers.
fn elt_bytes(fp16: bool) -> usize {
    if fp16 { 2 } else { 4 }
}

/// KataGo `applySharedInputStridedMatMuls`: `count` GEMMs sharing one input (B stride 0) over
/// weight matrices packed contiguously, writing the outputs `output_stride` elements apart.
/// Used for the Q/K/V projections and the FFN's linear and gate projections. Precision as
/// [`MatMulLayer`]'s.
#[expect(clippy::too_many_arguments, reason = "KataGo's arguments")]
pub(crate) fn apply_shared_input_strided_mat_muls(
    h: &CudaHandles,
    fp16: bool,
    name: &str,
    (out_channels, batch_size, in_channels): (i32, i32, i32),
    packed_weights: DevPtr,
    input: DevPtr,
    output: DevPtr,
    output_stride: i64,
    count: i32,
) -> Result<()> {
    let weight_stride = i64::from(in_channels) * i64::from(out_channels);
    let op = cublasOperation_t::CUBLAS_OP_N;
    let (m, n, k) = (out_channels, batch_size, in_channels);
    if !fp16 {
        let (alpha, beta) = (1.0f32, 0.0f32);
        // SAFETY: the buffers are the caller's, of these sizes as KataGo's.
        let s = unsafe {
            cublasSgemmStridedBatched(
                *h.blas.handle(),
                op,
                op,
                m,
                n,
                k,
                &raw const alpha,
                packed_weights as *const f32,
                m,
                weight_stride,
                input as *const f32,
                k,
                0,
                &raw const beta,
                output as *mut f32,
                m,
                output_stride,
                count,
            )
        };
        blas::check(s, name)
    } else {
        let hb = blas::half_blas()?;
        let (alpha, beta) = (HALF_ONE, HALF_ZERO);
        // SAFETY: as above.
        let s = unsafe {
            (hb.hgemm_strided_batched)(
                *h.blas.handle(),
                op,
                op,
                m,
                n,
                k,
                &raw const alpha,
                packed_weights as *const u16,
                m,
                weight_stride,
                input as *const u16,
                k,
                0,
                &raw const beta,
                output as *mut u16,
                m,
                output_stride,
                count,
            )
        };
        blas::check(s, name)
    }
}

/// KataGo `TransformerRMSNormLayer`: the RMS norm inside transformer blocks, a weight and no
/// bias, over NHWC.
struct TransformerRmsNormLayer {
    num_channels: i32,
    epsilon: f32,
    using_fp16: bool,
    weight_buf: DevBuf,
    zero_beta_buf: DevBuf,
}

impl TransformerRmsNormLayer {
    fn new(h: &CudaHandles, desc: &TransformerRmsNormDesc, use_fp16: bool) -> Result<Self> {
        let n = desc.num_channels as usize;
        assert_eq!(desc.weight.len(), n);
        Ok(Self {
            num_channels: desc.num_channels,
            epsilon: desc.epsilon,
            using_fp16: use_fp16,
            weight_buf: DevBuf::from_weights(&h.stream, &desc.weight, use_fp16)?,
            // TransformerRMSNorm has no bias.
            zero_beta_buf: DevBuf::from_weights(&h.stream, &vec![0.0; n], use_fp16)?,
        })
    }

    /// KataGo `TransformerRMSNormLayer::apply`: the norm of `input` (`[N, XY, C]`) into
    /// `output`, zero where `mask` is. With `residual_delta` (non-0), first
    /// `input += residual_delta * mask` in place, fused into the same kernel; `output` may be
    /// `residual_delta` then.
    #[expect(clippy::too_many_arguments, reason = "KataGo's arguments")]
    fn apply(
        &self,
        h: &CudaHandles,
        batch_size: i32,
        xy_size: i32,
        input: DevPtr,
        output: DevPtr,
        mask: DevPtr,
        residual_delta: DevPtr,
    ) -> Result<()> {
        let b = RmsNormBufs {
            input,
            out: output,
            gamma: self.weight_buf.ptr,
            beta: self.zero_beta_buf.ptr,
            mask,
        };
        let sh = RmsNormShape {
            n: batch_size,
            xy: xy_size,
            c: self.num_channels,
            epsilon: self.epsilon,
            activation: ACTIVATION_IDENTITY,
        };
        let (k, s, half) = (&h.kernels, &*h.stream, self.using_fp16);
        if residual_delta != 0 {
            hp::masked_residual_add_rms_norm_nhwc(k, s, half, b, residual_delta, sh)
        } else {
            hp::rms_norm_gamma_beta_nhwc(k, s, half, b, sh)
        }
    }
}

/// KataGo `RMSNormLayer`: the RMS norm at a trunk's tip, with a scale, a bias and an
/// activation, over each position or over the whole board (`spatial`).
pub(crate) struct RmsNormLayer {
    num_channels: i32,
    spatial: bool,
    activation: i32,
    epsilon: f32,
    xy: i32,
    using_fp16: bool,
    using_nhwc: bool,
    gamma_buf: DevBuf,
    beta_buf: DevBuf,
}

impl RmsNormLayer {
    /// KataGo `RMSNormLayer::RMSNormLayer`.
    pub(crate) fn new(
        h: &CudaHandles,
        desc: &RmsNormLayerDesc,
        act: i32,
        xy: i32,
        use_fp16: bool,
        use_nhwc: bool,
    ) -> Result<Self> {
        let n = desc.num_channels as usize;
        assert_eq!(desc.gamma.len(), n);
        assert_eq!(desc.beta.len(), n);
        // The kernels apply only RELU/MISH/SILU and treat anything else as identity, so an
        // unsupported kind (such as MISH_SCALE8) fails loudly instead.
        if ![
            ACTIVATION_IDENTITY,
            ACTIVATION_RELU,
            ACTIVATION_MISH,
            ACTIVATION_SILU,
        ]
        .contains(&act)
        {
            return Err(err(format!(
                "{}: RMSNorm layer unsupported activation: {act}",
                desc.name
            )));
        }
        Ok(Self {
            num_channels: desc.num_channels,
            spatial: desc.spatial,
            activation: act,
            epsilon: desc.epsilon,
            xy,
            using_fp16: use_fp16,
            using_nhwc: use_nhwc,
            gamma_buf: DevBuf::from_weights(&h.stream, &desc.gamma, use_fp16)?,
            beta_buf: DevBuf::from_weights(&h.stream, &desc.beta, use_fp16)?,
        })
    }

    /// KataGo `RMSNormLayer::apply`.
    #[expect(clippy::too_many_arguments, reason = "KataGo's arguments")]
    pub(crate) fn apply(
        &self,
        h: &CudaHandles,
        scratch: &ScratchBuffers,
        batch_size: i32,
        input: DevPtr,
        output: DevPtr,
        mask: DevPtr,
        mask_sum: DevPtr,
    ) -> Result<()> {
        let b = RmsNormBufs {
            input,
            out: output,
            gamma: self.gamma_buf.ptr,
            beta: self.beta_buf.ptr,
            mask,
        };
        let sh = RmsNormShape {
            n: batch_size,
            xy: self.xy,
            c: self.num_channels,
            epsilon: self.epsilon,
            activation: self.activation,
        };
        let (k, s, half) = (&h.kernels, &*h.stream, self.using_fp16);
        if !self.spatial {
            if self.using_nhwc {
                hp::rms_norm_gamma_beta_nhwc(k, s, half, b, sh)
            } else {
                hp::rms_norm_gamma_beta_nchw(k, s, half, b, sh)
            }
        } else {
            // Floats whatever the precision: the partial sums of each block plus the reduced
            // value of each batch element.
            let sum_sq =
                scratch.take(scratch.get_buf_size_float(CUDA_SPATIAL_RMSNORM_SUMSQ_STRIDE))?;
            hp::spatial_rms_norm(k, s, half, self.using_nhwc, b, mask_sum, sh, sum_sq.buf())
        }
    }
}

/// How an attention block rotates its queries and keys.
enum RopeBufs {
    None,
    /// Fixed RoPE: the cos and sin tables.
    Tables {
        cos: DevBuf,
        sin: DevBuf,
    },
    /// Learnable RoPE: the frequencies of each head (floats), cos and sin recomputed in the
    /// kernel.
    Freqs(DevBuf),
}

/// How an attention block computes Q, K and V.
enum QkvProj {
    /// One GEMM into an interleaved `[tokens, q|k|v]` buffer (fp16, mma attention).
    Combined(DevBuf),
    /// One strided-batched GEMM over the three packed weights, all of one shape.
    Packed(DevBuf),
    /// Three GEMMs.
    Separate(Box<[MatMulLayer; 3]>),
}

/// KataGo `TransformerAttentionBlock`.
pub(crate) struct TransformerAttentionBlock {
    name: String,
    num_heads: i32,
    num_kv_heads: i32,
    q_head_dim: i32,
    v_head_dim: i32,
    in_channels: i32,
    nn_x_len: i32,
    seq_len: i32,
    using_fp16: bool,
    pre_ln: TransformerRmsNormLayer,
    out_proj: MatMulLayer,
    qkv: QkvProj,
    rope: RopeBufs,
    rope_num_pairs: i32,
}

/// KataGo `TransformerAttentionBlock::shouldCombineQKV`.
fn should_combine_qkv(h: &CudaHandles, desc: &TransformerAttentionDesc, use_fp16: bool) -> bool {
    use_fp16
        && h.mma_attention_enabled
        && h.combine_qkv
        && desc.q_proj.in_channels == desc.k_proj.in_channels
        && desc.q_proj.in_channels == desc.v_proj.in_channels
        && hp::flash_attention_mma_supports_shape(
            desc.num_heads,
            desc.num_kv_heads,
            desc.q_head_dim,
            desc.v_head_dim,
        )
}

impl TransformerAttentionBlock {
    /// KataGo `TransformerAttentionBlock::TransformerAttentionBlock`.
    pub(crate) fn new(
        h: &CudaHandles,
        desc: &TransformerAttentionDesc,
        (nn_x_len, nn_y_len): (i32, i32),
        use_fp16: bool,
        use_nhwc: bool,
    ) -> Result<Self> {
        if !use_nhwc {
            return Err(err(
                "Transformer blocks with NCHW layout are not yet supported by the CUDA backend",
            ));
        }
        let (nh, nkv, qd, vd) = (
            desc.num_heads,
            desc.num_kv_heads,
            desc.q_head_dim,
            desc.v_head_dim,
        );
        // The Q, K and V slices of the packed buffer must be 16-byte aligned for attention.
        if nh * qd % 8 != 0 || nkv * qd % 8 != 0 || nkv * vd % 8 != 0 {
            return Err(err(format!(
                "{}: CUDA backend requires each of the attention Q, K, and V projections to have a total channel count (numHeads * headDim) that is a multiple of 8, got {}, {}, {}",
                desc.name,
                nh * qd,
                nkv * qd,
                nkv * vd
            )));
        }
        // Refuse at load a shape no kernel can run, rather than at the first evaluation.
        let mma_runs = use_fp16
            && h.mma_attention_enabled
            && hp::flash_attention_mma_supports_shape(nh, nkv, qd, vd);
        if !mma_runs && !hp::flash_attention_supports_shape(qd, vd) {
            let precision = if use_fp16 { "" } else { " in FP32" };
            return Err(err(format!(
                "{}: CUDA backend has no attention kernel for query and value head dims {qd} and {vd}{precision}",
                desc.name
            )));
        }
        let in_channels = desc.q_proj.in_channels;
        let same_qkv_shapes = desc.q_proj.in_channels == desc.k_proj.in_channels
            && desc.q_proj.in_channels == desc.v_proj.in_channels
            && desc.q_proj.out_channels == desc.k_proj.out_channels
            && desc.q_proj.out_channels == desc.v_proj.out_channels;
        let qkv = if should_combine_qkv(h, desc, use_fp16) {
            // Interleaved per input channel: the q, k, then v output weights of each input
            // channel, `[inChannels, qTotal+kTotal+vTotal]` in-major.
            let (q_tot, k_tot, v_tot) =
                ((nh * qd) as usize, (nkv * qd) as usize, (nkv * vd) as usize);
            let combined = q_tot + k_tot + v_tot;
            let ic = in_channels as usize;
            assert_eq!(desc.q_proj.weights.len(), ic * q_tot);
            assert_eq!(desc.k_proj.weights.len(), ic * k_tot);
            assert_eq!(desc.v_proj.weights.len(), ic * v_tot);
            let mut packed = vec![0.0f32; ic * combined];
            for (i, row) in packed.chunks_exact_mut(combined).enumerate() {
                row[..q_tot].copy_from_slice(&desc.q_proj.weights[i * q_tot..(i + 1) * q_tot]);
                row[q_tot..q_tot + k_tot]
                    .copy_from_slice(&desc.k_proj.weights[i * k_tot..(i + 1) * k_tot]);
                row[q_tot + k_tot..]
                    .copy_from_slice(&desc.v_proj.weights[i * v_tot..(i + 1) * v_tot]);
            }
            QkvProj::Combined(DevBuf::from_weights(&h.stream, &packed, use_fp16)?)
        } else if same_qkv_shapes {
            let packed: Vec<f32> = [&desc.q_proj, &desc.k_proj, &desc.v_proj]
                .iter()
                .flat_map(|p| p.weights.iter().copied())
                .collect();
            QkvProj::Packed(DevBuf::from_weights(&h.stream, &packed, use_fp16)?)
        } else {
            QkvProj::Separate(Box::new([
                MatMulLayer::new(h, &desc.q_proj, use_fp16)?,
                MatMulLayer::new(h, &desc.k_proj, use_fp16)?,
                MatMulLayer::new(h, &desc.v_proj, use_fp16)?,
            ]))
        };
        let rope_num_pairs = qd / 2;
        let rope = match &desc.rope {
            Rope::None => RopeBufs::None,
            // Table-free: the per-head frequencies, cos and sin recomputed in the kernel.
            Rope::Learnable(freqs) => {
                assert_eq!(freqs.len(), (nkv * rope_num_pairs * 2) as usize);
                RopeBufs::Freqs(DevBuf::from_weights(&h.stream, freqs, false)?)
            }
            Rope::Fixed(_) => {
                let t = RopeTables::new(
                    &desc.rope,
                    rope_num_pairs as usize,
                    qd as usize,
                    nn_x_len as usize,
                    nn_y_len as usize,
                );
                RopeBufs::Tables {
                    cos: DevBuf::from_weights(&h.stream, &t.cos, use_fp16)?,
                    sin: DevBuf::from_weights(&h.stream, &t.sin, use_fp16)?,
                }
            }
        };
        Ok(Self {
            name: desc.name.clone(),
            num_heads: nh,
            num_kv_heads: nkv,
            q_head_dim: qd,
            v_head_dim: vd,
            in_channels,
            nn_x_len,
            seq_len: nn_x_len * nn_y_len,
            using_fp16: use_fp16,
            pre_ln: TransformerRmsNormLayer::new(h, &desc.pre_ln, use_fp16)?,
            out_proj: MatMulLayer::new(h, &desc.out_proj, use_fp16)?,
            qkv,
            rope,
            rope_num_pairs,
        })
    }

    /// KataGo `TransformerAttentionBlock::apply`. `pending` carries a deferred masked residual
    /// delta of the trunk between transformer blocks (see `BlockStack::apply`): one there on
    /// entry is added into `trunk` fused with the pre-norm, and on exit this block's own delta
    /// is left there instead of being added.
    pub(crate) fn apply(
        &self,
        h: &CudaHandles,
        scratch: &ScratchBuffers,
        batch_size: i32,
        (trunk, trunk_scratch, mask): (DevPtr, DevPtr, DevPtr),
        mut pending: Option<&mut DevPtr>,
    ) -> Result<()> {
        let seq_len = self.seq_len;
        let q_total = self.num_heads * self.q_head_dim;
        let k_total = self.num_kv_heads * self.q_head_dim;
        let v_total = self.num_kv_heads * self.v_head_dim;
        let fp16 = self.using_fp16;
        let (k, s) = (&h.kernels, &*h.stream);

        // RMS norm and mask zeroing, with any deferred residual add fused in.
        let delta_in = pending.as_deref().copied().unwrap_or(0);
        self.pre_ln
            .apply(h, batch_size, seq_len, trunk, trunk_scratch, mask, delta_in)?;
        if let Some(p) = pending.as_deref_mut() {
            *p = 0;
        }

        // Q/K/V projections. trunkScratch is [N, XY, C] = [C, N*seqLen] column-major. The
        // buffers are sized by the max batch size, as KataGo's.
        let mat_batch = batch_size * seq_len;
        let qkv_buf = scratch.take(scratch.get_buf_size_xy(q_total + k_total + v_total))?;
        let q_ptr = qkv_buf.buf();
        let (k_ptr, v_ptr, q_stride, kv_stride);
        match &self.qkv {
            QkvProj::Combined(w) => {
                let combined = q_total + k_total + v_total;
                k_ptr = q_ptr + q_total as u64 * 2;
                v_ptr = q_ptr + (q_total + k_total) as u64 * 2;
                q_stride = combined;
                kv_stride = combined;
                assert!(q_total % 8 == 0 && k_total % 8 == 0);
                apply_shared_input_strided_mat_muls(
                    h,
                    fp16,
                    &self.name,
                    (combined, mat_batch, self.in_channels),
                    w.ptr,
                    trunk_scratch,
                    q_ptr,
                    0,
                    1,
                )?;
            }
            proj => {
                k_ptr = q_ptr + scratch.get_buf_size_xy(q_total) as u64;
                v_ptr = q_ptr + scratch.get_buf_size_xy(q_total + k_total) as u64;
                q_stride = q_total;
                kv_stride = k_total;
                assert!(scratch.get_buf_size_xy(q_total).is_multiple_of(16));
                assert!(
                    scratch
                        .get_buf_size_xy(q_total + k_total)
                        .is_multiple_of(16)
                );
                match proj {
                    QkvProj::Packed(w) => {
                        let stride = scratch.get_buf_size_xy(q_total) / elt_bytes(fp16);
                        apply_shared_input_strided_mat_muls(
                            h,
                            fp16,
                            &self.name,
                            (q_total, mat_batch, self.in_channels),
                            w.ptr,
                            trunk_scratch,
                            q_ptr,
                            stride as i64,
                            3,
                        )?;
                    }
                    QkvProj::Separate(p) => {
                        for (layer, out) in p.iter().zip([q_ptr, k_ptr, v_ptr]) {
                            layer.apply(h, mat_batch, trunk_scratch, out, false)?;
                        }
                    }
                    QkvProj::Combined(_) => unreachable!(),
                }
            }
        }

        self.apply_rope(h, batch_size, (q_ptr, k_ptr), (q_stride, kv_stride))?;

        // Scaled dot-product attention: the tensor-core mma flash kernel (fp16, sm_75+), else
        // the scalar online-softmax kernel. attnOut is [batchSize*seqLen, numHeads*vHeadDim].
        let attn_out = scratch.take(scratch.get_buf_size_xy(self.num_heads * self.v_head_dim))?;
        let args = AttentionArgs {
            q: q_ptr,
            k: k_ptr,
            v: v_ptr,
            mask,
            output: attn_out.buf(),
            batch: batch_size,
            seq_len,
            num_heads: self.num_heads,
            num_kv_heads: self.num_kv_heads,
            q_head_dim: self.q_head_dim,
            v_head_dim: self.v_head_dim,
        };
        let used_mma = fp16
            && h.mma_attention_enabled
            && hp::flash_attention_mma(k, s, args, q_stride, kv_stride, h.mma_accumulation)?;
        if !used_mma {
            // The fallback assumes the packed layout; the combined one was chosen only for
            // shapes the mma kernel takes, so only a launch limit gets here.
            if matches!(self.qkv, QkvProj::Combined(_)) {
                return Err(err(format!(
                    "{}: combined QKV layout requires the mma attention kernel, which rejected this launch (batch {batch_size}); a batch size over 65535 is unsupported, anything else is a bug",
                    self.name
                )));
            }
            hp::flash_attention(k, s, fp16, args)?;
        }

        // Output projection and residual addition. With no mask, the residual folds into the
        // GEMM. With a mask it stays a separate masked add, so that off-board values (nonzero
        // after attention) cannot grow block over block and overflow fp16.
        if mask == 0 {
            self.out_proj
                .apply(h, mat_batch, attn_out.buf(), trunk, true)
        } else {
            self.out_proj
                .apply(h, mat_batch, attn_out.buf(), trunk_scratch, false)?;
            if let Some(p) = pending {
                // Deferred, so that the next block can fuse it into its pre-norm.
                *p = trunk_scratch;
                Ok(())
            } else {
                let c = self.in_channels;
                hp::masked_residual_add_nhwc(
                    k,
                    s,
                    fp16,
                    trunk,
                    trunk_scratch,
                    mask,
                    batch_size,
                    seq_len,
                    c,
                )
            }
        }
    }

    /// Step 3 of KataGo's `apply`: RoPE on Q and K.
    fn apply_rope(
        &self,
        h: &CudaHandles,
        batch_size: i32,
        (q_ptr, k_ptr): (DevPtr, DevPtr),
        (q_stride, kv_stride): (i32, i32),
    ) -> Result<()> {
        let (k, s, fp16) = (&h.kernels, &*h.stream, self.using_fp16);
        let sh = |num_heads| RopeShape {
            batch: batch_size,
            seq_len: self.seq_len,
            num_heads,
            num_kv_heads: self.num_kv_heads,
            q_head_dim: self.q_head_dim,
            num_pairs: self.rope_num_pairs,
        };
        // The fused Q+K kernels assume each KV head maps to whole query heads.
        let fuse_qk = self.num_heads % self.num_kv_heads == 0;
        assert!(fuse_qk || !matches!(self.qkv, QkvProj::Combined(_)));
        let (nh, nkv) = (self.num_heads, self.num_kv_heads);
        match &self.rope {
            RopeBufs::None => Ok(()),
            RopeBufs::Freqs(f) => {
                if fuse_qk {
                    hp::apply_rope_qk_learnable_recompute(
                        k,
                        s,
                        fp16,
                        q_ptr,
                        k_ptr,
                        f.ptr,
                        sh(nh),
                        q_stride,
                        kv_stride,
                        self.nn_x_len,
                    )
                } else {
                    let x = self.nn_x_len;
                    hp::apply_rope_learnable_recompute(k, s, fp16, q_ptr, f.ptr, sh(nh), x)?;
                    hp::apply_rope_learnable_recompute(k, s, fp16, k_ptr, f.ptr, sh(nkv), x)
                }
            }
            RopeBufs::Tables { cos, sin } => {
                if fuse_qk {
                    hp::apply_rope_qk(
                        k,
                        s,
                        fp16,
                        q_ptr,
                        k_ptr,
                        cos.ptr,
                        sin.ptr,
                        sh(nh),
                        q_stride,
                        kv_stride,
                        false,
                    )
                } else {
                    hp::apply_rope(k, s, fp16, q_ptr, cos.ptr, sin.ptr, sh(nh), false)?;
                    hp::apply_rope(k, s, fp16, k_ptr, cos.ptr, sin.ptr, sh(nkv), false)
                }
            }
        }
    }
}

/// KataGo `TransformerFFNBlock` (SwiGLU only, as KataGo's CUDA backend).
pub(crate) struct TransformerFfnBlock {
    name: String,
    num_channels: i32,
    ffn_channels: i32,
    seq_len: i32,
    using_fp16: bool,
    pre_ln: TransformerRmsNormLayer,
    linear2: MatMulLayer,
    /// linear1 and the gate, packed contiguously in-major.
    ffn_packed_weights: DevBuf,
}

impl TransformerFfnBlock {
    /// KataGo `TransformerFFNBlock::TransformerFFNBlock`.
    pub(crate) fn new(
        h: &CudaHandles,
        desc: &TransformerFfnDesc,
        seq_len: i32,
        use_fp16: bool,
        use_nhwc: bool,
    ) -> Result<Self> {
        let Some(gate) = &desc.linear_gate else {
            return Err(err(
                "Non-SwiGLU transformer FFN is not yet supported in CUDA backend",
            ));
        };
        if !use_nhwc {
            return Err(err(
                "Transformer blocks with NCHW layout are not yet supported by the CUDA backend",
            ));
        }
        assert_eq!(gate.in_channels, desc.linear1.in_channels);
        assert_eq!(gate.out_channels, desc.linear1.out_channels);
        assert_eq!(desc.linear1.in_channels, desc.num_channels);
        assert_eq!(desc.linear1.out_channels, desc.ffn_channels);
        let packed: Vec<f32> = desc
            .linear1
            .weights
            .iter()
            .chain(&gate.weights)
            .copied()
            .collect();
        Ok(Self {
            name: desc.name.clone(),
            num_channels: desc.num_channels,
            ffn_channels: desc.ffn_channels,
            seq_len,
            using_fp16: use_fp16,
            pre_ln: TransformerRmsNormLayer::new(h, &desc.pre_ln, use_fp16)?,
            linear2: MatMulLayer::new(h, &desc.linear2, use_fp16)?,
            ffn_packed_weights: DevBuf::from_weights(&h.stream, &packed, use_fp16)?,
        })
    }

    /// KataGo `TransformerFFNBlock::apply`; `pending` as
    /// [`TransformerAttentionBlock::apply`]'s.
    pub(crate) fn apply(
        &self,
        h: &CudaHandles,
        scratch: &ScratchBuffers,
        batch_size: i32,
        (trunk, trunk_scratch, mask): (DevPtr, DevPtr, DevPtr),
        mut pending: Option<&mut DevPtr>,
    ) -> Result<()> {
        let seq_len = self.seq_len;
        let mat_batch = batch_size * seq_len;
        let fp16 = self.using_fp16;
        let (k, s) = (&h.kernels, &*h.stream);

        // RMS norm, with any deferred residual add fused in.
        let delta_in = pending.as_deref().copied().unwrap_or(0);
        self.pre_ln
            .apply(h, batch_size, seq_len, trunk, trunk_scratch, mask, delta_in)?;
        if let Some(p) = pending.as_deref_mut() {
            *p = 0;
        }

        // linear1 and the gate in one strided-batched GEMM over the shared input, then SwiGLU.
        // The gate starts at a 16-byte boundary: the fp16 SwiGLU kernel reads pairs of halves.
        let half_bytes = scratch.get_buf_size_xy(self.ffn_channels);
        let gate_offset = half_bytes.next_multiple_of(16);
        let ffn_buf = scratch.take(gate_offset + half_bytes)?;
        let gate_ptr = ffn_buf.buf() + gate_offset as u64;
        let stride = gate_offset / elt_bytes(fp16);
        apply_shared_input_strided_mat_muls(
            h,
            fp16,
            &self.name,
            (self.ffn_channels, mat_batch, self.num_channels),
            self.ffn_packed_weights.ptr,
            trunk_scratch,
            ffn_buf.buf(),
            stride as i64,
            2,
        )?;
        let total = i64::from(self.ffn_channels) * i64::from(mat_batch);
        if total > MAX_ELEMENTS_INT32_INDEXED {
            return Err(err(
                "CUDA SwiGLU element count exceeds the 32-bit index limit used by the kernel",
            ));
        }
        #[expect(clippy::cast_possible_truncation, reason = "checked just above")]
        let total = total as i32;
        hp::swiglu(k, s, fp16, ffn_buf.buf(), gate_ptr, ffn_buf.buf(), total)?;

        // linear2 back to the trunk's channels, and the residual addition, as the attention
        // block's output projection.
        if mask == 0 {
            self.linear2.apply(h, mat_batch, ffn_buf.buf(), trunk, true)
        } else {
            self.linear2
                .apply(h, mat_batch, ffn_buf.buf(), trunk_scratch, false)?;
            if let Some(p) = pending {
                *p = trunk_scratch;
                Ok(())
            } else {
                hp::masked_residual_add_nhwc(
                    k,
                    s,
                    fp16,
                    trunk,
                    trunk_scratch,
                    mask,
                    batch_size,
                    seq_len,
                    self.num_channels,
                )
            }
        }
    }
}
