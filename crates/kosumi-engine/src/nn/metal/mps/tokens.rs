//! The transformer blocks, and the nested bottleneck blocks made only of them, in the token-major
//! layout `[batch × y × x, channels]`, where each row holds the channels of one board position
//! and every projection is one matrix multiplication. KataGo 1.19.0 `metallayers.swift`, "Token-major
//! Layers".

use super::{Binary, Builder, Float, Ops, Reduce, Unary, cast_if_needed, check_dilation, n, s};
use crate::nn::desc::{
    BatchNormLayerDesc, Block, ConvLayerDesc, MatMulLayerDesc, NestedBottleneckResidualBlockDesc,
    Rope, TransformerAttentionDesc, TransformerFfnDesc, TransformerRmsNormDesc,
};

/// What a key off the board adds to its attention scores, negated, before the softmax.
const OFF_BOARD_BIAS_F32: f64 = 1.0e9;
/// The same in f16, where 1e9 would be infinite, and 0 times it NaN at every key on the board.
const OFF_BOARD_BIAS_F16: f64 = 3.0e4;

/// Whether the block, with every block inside it, is computed in this layout.
/// `TokenLayout.supports`.
pub(super) fn supports(block: &Block) -> bool {
    let is_1x1 = |c: &ConvLayerDesc| c.conv_x_size == 1 && c.conv_y_size == 1;
    match block {
        Block::TransformerAttention(_) | Block::TransformerFfn(_) => true,
        Block::NestedBottleneck(d) => {
            is_1x1(&d.pre_conv) && is_1x1(&d.post_conv) && d.blocks.iter().all(supports)
        }
        Block::Ordinary(_) | Block::GlobalPooling(_) => false,
    }
}

/// The mask as these blocks use it. The tensors of `TokenContext`, both `None` with
/// `optimizeIdentityMask`, where every board fills the net.
pub(super) struct TokenMask<T> {
    /// `[batch × seq, 1]`.
    rows: Option<T>,
    /// `[batch, 1, 1, seq]`: 0 for a key on the board, far below 0 for one off it.
    key_bias: Option<T>,
}

impl<O: Ops> Builder<'_, O> {
    /// `TokenContext.init`.
    pub(super) fn token_mask(&mut self) -> TokenMask<O::T> {
        if self.exact {
            return TokenMask {
                rows: None,
                key_bias: None,
            };
        }
        let seq = s(self.nn_x * self.nn_y);
        let o = &mut *self.o;
        let float = o.float(&self.mask);
        let rows = o.reshape(&self.mask, &[-1, 1]);
        let keys = o.reshape(&self.mask, &[-1, 1, 1, seq]);
        let one = o.scalar(1.0, float);
        let big = match float {
            Float::F32 => OFF_BOARD_BIAS_F32,
            Float::F16 => OFF_BOARD_BIAS_F16,
        };
        let big = o.scalar(big, float);
        let m1 = o.binary(Binary::Sub, &keys, &one);
        let key_bias = o.binary(Binary::Mul, &m1, &big);
        TokenMask {
            rows: Some(rows),
            key_bias: Some(key_bias),
        }
    }

    /// `x` with the rows off the board zeroed. `TokenContext.masked`.
    fn masked(&mut self, x: O::T, mask: &TokenMask<O::T>) -> O::T {
        match &mask.rows {
            Some(rows) => self.o.binary(Binary::Mul, &x, rows),
            None => x,
        }
    }

    /// `blocks`, all of which [`supports`], on an NCHW tensor. `TokenLayout.fromNCHW`,
    /// `TokenBlocks.apply` and `TokenLayout.toNCHW`.
    pub(super) fn token_run(
        &mut self,
        x: &O::T,
        blocks: &[Block],
        mask: &TokenMask<O::T>,
    ) -> Result<O::T, String> {
        let Some(channels) = blocks.first().map(channels_of) else {
            return Ok(x.clone());
        };
        let nhwc = self.o.transpose(x, &[0, 2, 3, 1]);
        let rows = self.o.reshape(&nhwc, &[-1, s(channels)]);
        let out = self.token_blocks(&rows, blocks, mask)?;
        let shape = [-1, s(self.nn_y), s(self.nn_x), s(channels)];
        let nhwc = self.o.reshape(&out, &shape);
        Ok(self.o.transpose(&nhwc, &[0, 3, 1, 2]))
    }

    /// `TokenBlocks.apply`.
    fn token_blocks(
        &mut self,
        x: &O::T,
        blocks: &[Block],
        mask: &TokenMask<O::T>,
    ) -> Result<O::T, String> {
        let mut x = x.clone();
        for b in blocks {
            x = match b {
                Block::TransformerAttention(d) => self.token_attention(&x, d, mask),
                Block::TransformerFfn(d) => self.token_ffn(&x, d, mask)?,
                Block::NestedBottleneck(d) => self.token_nested(&x, d, mask)?,
                Block::Ordinary(_) | Block::GlobalPooling(_) => {
                    unreachable!("a block `supports` refuses")
                }
            };
        }
        Ok(x)
    }

    /// `TokenNestedBottleneckBlock`.
    fn token_nested(
        &mut self,
        x: &O::T,
        d: &NestedBottleneckResidualBlockDesc,
        mask: &TokenMask<O::T>,
    ) -> Result<O::T, String> {
        let a = self.token_batch_norm(x, &d.pre_bn, mask);
        let a = self.act(&a, d.pre_activation.activation);
        let p = self.token_conv1x1(&a, &d.pre_conv)?;
        let inner = self.token_blocks(&p, &d.blocks, mask)?;
        let m = self.token_batch_norm(&inner, &d.post_bn, mask);
        let m = self.act(&m, d.post_activation.activation);
        let out = self.token_conv1x1(&m, &d.post_conv)?;
        Ok(self.o.binary(Binary::Add, x, &out))
    }

    /// A 1×1 convolution as a matrix multiplication, its `[out, in]` weights transposed.
    /// `TokenContext.conv1x1Weights`.
    fn token_conv1x1(&mut self, x: &O::T, d: &ConvLayerDesc) -> Result<O::T, String> {
        check_dilation(d)?;
        let (inc, outc) = (n(d.in_channels), n(d.out_channels));
        let weights: Vec<f32> = (0..inc)
            .flat_map(|i| (0..outc).map(move |o| d.weights[o * inc + i]))
            .collect();
        let float = self.o.float(x);
        let w = self.o.constant(&weights, &[inc, outc], float);
        Ok(self.o.matmul(x, &w))
    }

    /// `TokenContext.batchNorm`.
    fn token_batch_norm(
        &mut self,
        x: &O::T,
        d: &BatchNormLayerDesc,
        mask: &TokenMask<O::T>,
    ) -> O::T {
        let o = &mut *self.o;
        let (shape, float) = ([1, n(d.num_channels)], o.float(x));
        let scale = o.constant(&d.merged_scale, &shape, float);
        let bias = o.constant(&d.merged_bias, &shape, float);
        let scaled = o.binary(Binary::Mul, x, &scale);
        let normalized = o.binary(Binary::Add, &scaled, &bias);
        self.masked(normalized, mask)
    }

    /// `TokenContext.rmsNorm`: over the channels of each row, whose sum of squares is in f32,
    /// since it can overflow f16.
    fn token_rms_norm(
        &mut self,
        x: &O::T,
        d: &TransformerRmsNormDesc,
        mask: &TokenMask<O::T>,
    ) -> O::T {
        let c = n(d.num_channels);
        let o = &mut *self.o;
        let float = o.float(x);
        let x32 = cast_if_needed(o, x, Float::F32);
        let sq = o.unary(Unary::Square, &x32);
        let sum_sq = o.reduce(Reduce::Sum, &sq, &[1]);
        let inv_c = o.scalar(1.0 / c as f64, Float::F32);
        let mean_sq = o.binary(Binary::Mul, &sum_sq, &inv_c);
        let eps = o.scalar(f64::from(d.epsilon), Float::F32);
        let plus = o.binary(Binary::Add, &mean_sq, &eps);
        let rms = o.unary(Unary::Sqrt, &plus);
        let rms = cast_if_needed(o, &rms, float);
        let normalized = o.binary(Binary::Div, x, &rms);
        let w = o.constant(&d.weight, &[1, c], float);
        let scaled = o.binary(Binary::Mul, &normalized, &w);
        self.masked(scaled, mask)
    }

    /// `x` times the weights of `layers` side by side, each times its factor, so that one
    /// multiplication computes them all. `TokenContext.concatenatedWeights`.
    fn token_matmul(&mut self, x: &O::T, layers: &[(&MatMulLayerDesc, f32)]) -> O::T {
        let inc = n(layers[0].0.in_channels);
        let total = layers.iter().map(|(d, _)| n(d.out_channels)).sum();
        let mut weights = Vec::with_capacity(inc * total);
        for row in 0..inc {
            for (d, factor) in layers {
                let outc = n(d.out_channels);
                let of_row = &d.weights[row * outc..][..outc];
                weights.extend(of_row.iter().map(|w| w * factor));
            }
        }
        let float = self.o.float(x);
        let w = self.o.constant(&weights, &[inc, total], float);
        self.o.matmul(x, &w)
    }

    /// Masks `out` and adds it to `x`: the end of both transformer blocks.
    fn token_residual(&mut self, x: &O::T, out: &O::T, mask: &TokenMask<O::T>) -> O::T {
        let masked = self.masked(out.clone(), mask);
        self.o.binary(Binary::Add, x, &masked)
    }

    /// `TokenFFNBlock`: SwiGLU only, as KataGo's Metal backend.
    fn token_ffn(
        &mut self,
        x: &O::T,
        d: &TransformerFfnDesc,
        mask: &TokenMask<O::T>,
    ) -> Result<O::T, String> {
        let Some(gate) = &d.linear_gate else {
            return Err(format!(
                "{}: non-SwiGLU transformer FFN not supported in Metal backend",
                d.name
            ));
        };
        let normed = self.token_rms_norm(x, &d.pre_ln, mask);
        let both = self.token_matmul(&normed, &[(&d.linear1, 1.0), (gate, 1.0)]);
        let c = n(d.ffn_channels);
        let halves = self.o.split(&both, &[c, c], 1);
        let sig = self.o.unary(Unary::Sigmoid, &halves[0]);
        let silu = self.o.binary(Binary::Mul, &halves[0], &sig);
        let hidden = self.o.binary(Binary::Mul, &silu, &halves[1]);
        let out = self.token_matmul(&hidden, &[(&d.linear2, 1.0)]);
        Ok(self.token_residual(x, &out, mask))
    }

    /// `TokenAttentionBlock`.
    fn token_attention(
        &mut self,
        x: &O::T,
        d: &TransformerAttentionDesc,
        mask: &TokenMask<O::T>,
    ) -> O::T {
        let (heads, kv_heads) = (n(d.num_heads), n(d.num_kv_heads));
        let (qhd, vhd) = (n(d.q_head_dim), n(d.v_head_dim));
        let normed = self.token_rms_norm(x, &d.pre_ln, mask);
        // The scale of the scores goes into Q, which RoPE only rotates, rather than after the
        // product, to keep the f16 scores away from overflow.
        #[expect(clippy::cast_possible_truncation, reason = "KataGo's scale is an f32")]
        let scale = (1.0 / (qhd as f64).sqrt()) as f32;
        let layers = [(&d.q_proj, scale), (&d.k_proj, 1.0), (&d.v_proj, 1.0)];
        let qkv = self.token_matmul(&normed, &layers);
        let widths = [heads * qhd, kv_heads * qhd, kv_heads * vhd];
        let parts = self.o.split(&qkv, &widths, 1);
        let (mut q, mut k) = (parts[0].clone(), parts[1].clone());
        if !matches!(d.rope, Rope::None) {
            let q_tables = self.rope_tables(d, heads, |h| h * kv_heads / heads);
            let k_tables = if kv_heads == heads {
                q_tables.clone()
            } else {
                self.rope_tables(d, kv_heads, |h| h)
            };
            q = self.apply_rope(&q, &q_tables, heads * qhd);
            k = self.apply_rope(&k, &k_tables, kv_heads * qhd);
        }
        let qh = self.heads_of(&q, heads, qhd);
        let mut kh = self.heads_of(&k, kv_heads, qhd);
        let mut vh = self.heads_of(&parts[2], kv_heads, vhd);
        if kv_heads != heads {
            kh = self.repeat_kv_heads(&kh, kv_heads, heads / kv_heads);
            vh = self.repeat_kv_heads(&vh, kv_heads, heads / kv_heads);
        }
        let o = &mut *self.o;
        let kt = o.transpose(&kh, &[0, 1, 3, 2]);
        let scores = o.matmul(&qh, &kt);
        let scores = match &mask.key_bias {
            Some(key_bias) => o.binary(Binary::Add, &scores, key_bias),
            None => scores,
        };
        let attn = o.softmax(&scores, 3);
        let out = o.matmul(&attn, &vh);
        let heads_last = o.transpose(&out, &[0, 2, 1, 3]);
        let flat = o.reshape(&heads_last, &[-1, s(heads * vhd)]);
        let proj = self.token_matmul(&flat, &[(&d.out_proj, 1.0)]);
        self.token_residual(x, &proj, mask)
    }

    /// `[batch × seq, heads × dim]` as `[batch, heads, seq, dim]`. `toHeads`.
    fn heads_of(&mut self, x: &O::T, heads: usize, dim: usize) -> O::T {
        let seq = s(self.nn_x * self.nn_y);
        let r = self.o.reshape(x, &[-1, seq, s(heads), s(dim)]);
        self.o.transpose(&r, &[0, 2, 1, 3])
    }

    /// Each KV head `group` times in a row, by slices and a concat. `repeatKVHeads`.
    fn repeat_kv_heads(&mut self, x: &O::T, kv_heads: usize, group: usize) -> O::T {
        let mut heads = Vec::with_capacity(kv_heads * group);
        for kv in 0..kv_heads {
            let head = self.o.slice(x, 1, kv, 1);
            heads.extend(std::iter::repeat_n(head, group));
        }
        self.o.concat(&heads, 1)
    }

    /// Rotates each pair `(x0, x1)` of the rows of `width` values to `(x0 cos - x1 sin,
    /// x1 cos + x0 sin)`, as `x * cos + swapped pairs * signed sin`. `applyRope`.
    fn apply_rope(&mut self, x: &O::T, (cos, sin): &(O::T, O::T), width: usize) -> O::T {
        let seq = s(self.nn_x * self.nn_y);
        let width = s(width);
        let o = &mut *self.o;
        let x3 = o.reshape(x, &[-1, seq, width]);
        let pairs = o.reshape(x, &[-1, seq, width / 2, 2]);
        let swapped = o.reverse(&pairs, 3);
        let swapped = o.reshape(&swapped, &[-1, seq, width]);
        let straight = o.binary(Binary::Mul, &x3, cos);
        let crossed = o.binary(Binary::Mul, &swapped, sin);
        let rotated = o.binary(Binary::Add, &straight, &crossed);
        o.reshape(&rotated, &[-1, width])
    }

    /// The cos and sin tables `[1, seq, heads × head dim]` of a block's RoPE, head `h` using the
    /// frequencies of KV head `kv_of(h)`. Both values of a pair have its cosine; the sine is
    /// negated for the first. `makeRopeTables`.
    fn rope_tables(
        &mut self,
        d: &TransformerAttentionDesc,
        heads: usize,
        kv_of: impl Fn(usize) -> usize,
    ) -> (O::T, O::T) {
        let (seq, head_dim) = (self.nn_x * self.nn_y, n(d.q_head_dim));
        let width = heads * head_dim;
        let mut cos = vec![0.0f32; seq * width];
        let mut sin = vec![0.0f32; seq * width];
        for xy in 0..seq {
            let (y, x) = ((xy / self.nn_x) as f32, (xy % self.nn_x) as f32);
            for h in 0..heads {
                let kvh = kv_of(h);
                for p in 0..head_dim / 2 {
                    let angle = rope_angle(d, kvh, p, x, y);
                    let i = xy * width + h * head_dim + 2 * p;
                    cos[i..i + 2].fill(angle.cos());
                    sin[i] = -angle.sin();
                    sin[i + 1] = angle.sin();
                }
            }
        }
        let (shape, float) = ([1, seq, width], self.o.float(&self.mask));
        (
            self.o.constant(&cos, &shape, float),
            self.o.constant(&sin, &shape, float),
        )
    }
}

/// The angle by which RoPE turns pair `p` of KV head `kvh` at column `x` and row `y`. From
/// `makeRopeTables`.
fn rope_angle(d: &TransformerAttentionDesc, kvh: usize, p: usize, x: f32, y: f32) -> f32 {
    let dim_half = n(d.q_head_dim) / 2;
    let pairs_per_dim = dim_half / 2;
    match &d.rope {
        Rope::Learnable(freqs) => {
            let i = (kvh * dim_half + p) * 2;
            x * freqs[i] + y * freqs[i + 1]
        }
        Rope::Fixed(theta) => {
            let (pp, coord) = if p < pairs_per_dim {
                (p, y)
            } else {
                (p - pairs_per_dim, x)
            };
            let freq = 1.0 / theta.powf((2 * pp) as f32 / dim_half as f32);
            coord * freq
        }
        Rope::None => 0.0,
    }
}

/// The channels of the tensor the block takes and gives, for a block that [`supports`].
fn channels_of(block: &Block) -> usize {
    match block {
        Block::TransformerAttention(d) => n(d.pre_ln.num_channels),
        Block::TransformerFfn(d) => n(d.num_channels),
        Block::NestedBottleneck(d) => n(d.pre_bn.num_channels),
        Block::Ordinary(d) => n(d.pre_bn.num_channels),
        Block::GlobalPooling(d) => n(d.pre_bn.num_channels),
    }
}
