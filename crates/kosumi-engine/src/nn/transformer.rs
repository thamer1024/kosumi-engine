//! Transformer blocks and the RMSNorm trunk tip, on the CPU in 32-bit floats.
//!
//! KataGo 1.19.0 `cpp/neuralnet/eigenbackend.cpp`: `TransformerRMSNormLayer`, `RMSNormLayer`,
//! `TransformerAttentionBlock` and `TransformerFFNBlock`, and `computeRopeCosSin` in
//! `cpp/neuralnet/desc.cpp`. Tensors are NHWC, as in the rest of [`super`].

use std::sync::{Arc, Mutex, PoisonError};

use super::super::cpu_kernels::{self, Act, Identity, Isa, Output, Sizes};
use super::super::desc::{
    Activation, ModelError, RmsNormLayerDesc, Rope, TransformerAttentionDesc, TransformerFfnDesc,
    TransformerRmsNormDesc,
};
use super::{Dims, Mask, MatMulLayer, SizedBuf, WeightPrecision};

/// The RMSNorm inside transformer blocks. KataGo `TransformerRMSNormLayer`.
pub(super) struct TransformerRmsNorm {
    epsilon: f32,
    weight: Vec<f32>,
    /// Zeros, since this norm has no bias.
    bias: Vec<f32>,
}

impl TransformerRmsNorm {
    fn new(desc: &TransformerRmsNormDesc) -> Self {
        Self {
            epsilon: desc.epsilon,
            weight: desc.weight.clone(),
            bias: vec![0.0; desc.weight.len()],
        }
    }

    /// Normalizes each position over its channels; zero off the board.
    fn apply(&self, mask: &Mask, input: &[f32], output: &mut [f32]) {
        let isa = Isa::detect();
        let c = self.weight.len();
        let rows = input.chunks_exact(c).zip(output.chunks_exact_mut(c));
        for ((row_in, row_out), &m) in rows.zip(&mask.mask) {
            if m == 0.0 {
                row_out.fill(0.0);
                continue;
            }
            let rms = inverse_rms(cpu_kernels::sum_of_squares(isa, row_in), c, self.epsilon);
            let norm = (&self.weight[..], &self.bias[..]);
            cpu_kernels::factor_norm_row::<Identity>(isa, row_in, rms, norm, row_out);
        }
    }
}

/// `1 / sqrt(sumSq / count + epsilon)`, as KataGo computes it in its RMSNorm layers.
fn inverse_rms(sum_sq: f32, count: usize, epsilon: f32) -> f32 {
    #[expect(
        clippy::cast_precision_loss,
        reason = "channel and position counts are small"
    )]
    let count = count as f32;
    1.0 / (sum_sq / count + epsilon).sqrt()
}

/// The RMSNorm at a trunk's tip, with its activation. KataGo `RMSNormLayer`.
pub(super) struct RmsNorm {
    epsilon: f32,
    spatial: bool,
    activation: Activation,
    gamma: Vec<f32>,
    beta: Vec<f32>,
}

impl RmsNorm {
    pub(super) fn new(desc: &RmsNormLayerDesc, activation: Activation) -> Self {
        Self {
            epsilon: desc.epsilon,
            spatial: desc.spatial,
            activation,
            gamma: desc.gamma.clone(),
            beta: desc.beta.clone(),
        }
    }

    pub(super) fn apply(&self, d: Dims, mask: &Mask, input: &[f32], output: &mut [f32]) {
        with_activation!(self.activation, |A| self
            .apply_rows::<A>(d, mask, input, output));
    }

    /// KataGo `RMSNormLayer::applyRows`.
    fn apply_rows<A: Act>(&self, d: Dims, mask: &Mask, input: &[f32], output: &mut [f32]) {
        let isa = Isa::detect();
        let c = self.gamma.len();
        let board = d.area() * c;
        let boards = input
            .chunks_exact(board)
            .zip(output.chunks_exact_mut(board));
        for ((rows_in, rows_out), mask_n) in boards.zip(mask.mask.chunks_exact(d.area())) {
            // Spatial: one scale over every channel of every position on the board.
            let shared_rms = self.spatial.then(|| {
                let (mut sum_sq, mut count) = (0.0f32, 0);
                for (row, &m) in rows_in.chunks_exact(c).zip(mask_n) {
                    if m != 0.0 {
                        sum_sq += cpu_kernels::sum_of_squares(isa, row);
                        count += 1;
                    }
                }
                inverse_rms(sum_sq, count * c, self.epsilon)
            });
            let rows = rows_in.chunks_exact(c).zip(rows_out.chunks_exact_mut(c));
            for ((row_in, row_out), &m) in rows.zip(mask_n) {
                if m == 0.0 {
                    row_out.fill(0.0);
                    continue;
                }
                let rms = shared_rms.unwrap_or_else(|| {
                    inverse_rms(cpu_kernels::sum_of_squares(isa, row_in), c, self.epsilon)
                });
                let norm = (&self.gamma[..], &self.beta[..]);
                cpu_kernels::factor_norm_row::<A>(isa, row_in, rms, norm, row_out);
            }
        }
    }
}

/// Adds `out × mask` to the trunk. The residual addition of KataGo's transformer blocks.
fn add_masked(mask: &Mask, out: &[f32], trunk: &mut [f32]) {
    let c = out.len() / mask.mask.len();
    let rows = trunk.chunks_exact_mut(c).zip(out.chunks_exact(c));
    for ((t, o), &m) in rows.zip(&mask.mask) {
        t.iter_mut().zip(o).for_each(|(t, o)| *t += o * m);
    }
}

/// The cos and sin of RoPE's angles for one board size, `[head][pair][position]` for
/// learned frequencies and `[pair][position]` for fixed ones. KataGo
/// `TransformerAttentionDesc::computeRopeCosSin`.
pub(crate) struct RopeTables {
    x_len: usize,
    y_len: usize,
    pub(crate) cos: Vec<f32>,
    pub(crate) sin: Vec<f32>,
}

/// Positions as floats.
#[expect(clippy::cast_precision_loss, reason = "board coordinates are small")]
fn coord(v: usize) -> f32 {
    v as f32
}

impl RopeTables {
    pub(crate) fn new(
        rope: &Rope,
        num_pairs: usize,
        q_head_dim: usize,
        x_len: usize,
        y_len: usize,
    ) -> Self {
        let seq = x_len * y_len;
        let mut angles = Vec::new();
        match rope {
            Rope::None => {}
            Rope::Learnable(freqs) => {
                // `freqs` is `(numKVHeads, numPairs, 2)`: angle = x × freqX + y × freqY.
                for f in freqs.as_chunks::<2>().0 {
                    for y in 0..y_len {
                        for x in 0..x_len {
                            angles.push(coord(x) * f[0] + coord(y) * f[1]);
                        }
                    }
                }
            }
            Rope::Fixed(theta) => {
                // The first half of the pairs turn with y, the second half with x.
                let pairs_per_dim = num_pairs / 2;
                let dim_half = coord(q_head_dim / 2);
                for p in 0..num_pairs {
                    let (use_y, p_adj) = if p < pairs_per_dim {
                        (true, p)
                    } else {
                        (false, p - pairs_per_dim)
                    };
                    let freq = 1.0 / theta.powf(coord(2 * p_adj) / dim_half);
                    for y in 0..y_len {
                        for x in 0..x_len {
                            angles.push(if use_y { coord(y) } else { coord(x) } * freq);
                        }
                    }
                }
            }
        }
        debug_assert!(angles.len().is_multiple_of(seq.max(1)));
        Self {
            x_len,
            y_len,
            cos: angles.iter().map(|a| a.cos()).collect(),
            sin: angles.iter().map(|a| a.sin()).collect(),
        }
    }
}

/// Self-attention over the board's positions. KataGo `TransformerAttentionBlock`.
pub(super) struct AttentionBlock {
    num_heads: usize,
    num_kv_heads: usize,
    q_head_dim: usize,
    v_head_dim: usize,
    rope: Rope,
    pre_ln: TransformerRmsNorm,
    q_proj: MatMulLayer,
    k_proj: MatMulLayer,
    v_proj: MatMulLayer,
    out_proj: MatMulLayer,
    /// The tables for the last board size, which is almost always the evaluator's.
    rope_tables: Mutex<Option<Arc<RotationTables>>>,
}

/// [`RopeTables`] ordered `[KV head, or 0 if fixed][position][pair]`, so that the pairs
/// turned together are next to each other. KataGo `TransformerAttentionBlock::ropeCosTable`.
struct RotationTables {
    x_len: usize,
    y_len: usize,
    cos: Vec<f32>,
    sin: Vec<f32>,
}

impl RotationTables {
    fn new(tables: &RopeTables, pairs: usize) -> Self {
        let seq = tables.x_len * tables.y_len;
        // A head of one channel has no pairs to turn.
        let reorder = |table: &[f32]| -> Vec<f32> {
            table
                .chunks_exact((pairs * seq).max(1))
                .flat_map(|head| {
                    (0..seq).flat_map(move |xy| (0..pairs).map(move |p| head[p * seq + xy]))
                })
                .collect()
        };
        Self {
            x_len: tables.x_len,
            y_len: tables.y_len,
            cos: reorder(&tables.cos),
            sin: reorder(&tables.sin),
        }
    }
}

/// The channel of the model's Q and K projections that goes to channel `oc` here: RoPE turns
/// pairs of adjacent channels, which vectorizes better with the first of every pair of a head
/// before the second of every pair. Only dot products of Q and K matter, so the order within
/// a head is free. KataGo `TransformerAttentionBlock::getRopeSplitChannel`.
fn rope_split_channel(rope: &Rope, head_dim: usize, oc: usize) -> usize {
    if matches!(rope, Rope::None) {
        return oc;
    }
    let pairs = head_dim / 2;
    let (head, c) = (oc / head_dim, oc % head_dim);
    let original = if c < pairs {
        2 * c
    } else if c < 2 * pairs {
        2 * (c - pairs) + 1
    } else {
        c
    };
    head * head_dim + original
}

/// The queries handled at once, in kernels' worth of rows, so that their scores stay in the L2
/// cache. KataGo `queryBlockSize`.
const QUERY_BLOCK_KERNELS: usize = 8;
/// Added to the scores of keys off the board to keep them from being the largest. KataGo
/// `keyMaskBias`.
const OFF_BOARD_BIAS: f32 = -1e30;

/// A positive count from a model file as a `usize`.
fn count(v: i32) -> usize {
    usize::try_from(v).expect("checked positive when loading")
}

impl AttentionBlock {
    pub(super) fn new(desc: &TransformerAttentionDesc, p: WeightPrecision) -> Self {
        let split = |oc| rope_split_channel(&desc.rope, count(desc.q_head_dim), oc);
        Self {
            num_heads: count(desc.num_heads),
            num_kv_heads: count(desc.num_kv_heads),
            q_head_dim: count(desc.q_head_dim),
            v_head_dim: count(desc.v_head_dim),
            rope: desc.rope.clone(),
            pre_ln: TransformerRmsNorm::new(&desc.pre_ln),
            q_proj: MatMulLayer::reordered(&desc.q_proj, p, split),
            k_proj: MatMulLayer::reordered(&desc.k_proj, p, split),
            v_proj: MatMulLayer::with(&desc.v_proj, p),
            out_proj: MatMulLayer::with(&desc.out_proj, p),
            rope_tables: Mutex::new(None),
        }
    }

    fn tables(&self, d: Dims) -> Arc<RotationTables> {
        let mut cached = self
            .rope_tables
            .lock()
            .unwrap_or_else(PoisonError::into_inner);
        match &*cached {
            Some(t) if t.x_len == d.x_len && t.y_len == d.y_len => Arc::clone(t),
            _ => {
                let pairs = self.q_head_dim / 2;
                let t = RopeTables::new(&self.rope, pairs, self.q_head_dim, d.x_len, d.y_len);
                let t = Arc::new(RotationTables::new(&t, pairs));
                *cached = Some(Arc::clone(&t));
                t
            }
        }
    }

    /// Rotates each pair of channels of each head by its position's angle. KataGo
    /// `TransformerAttentionBlock::applyRope`.
    fn apply_rope(&self, d: Dims, tables: &RotationTables, data: &mut [f32], num_heads: usize) {
        let isa = Isa::detect();
        let (seq, pairs, hd) = (d.area(), self.q_head_dim / 2, self.q_head_dim);
        let learnable = matches!(self.rope, Rope::Learnable(_));
        for (row, values) in data.chunks_exact_mut(num_heads * hd).enumerate() {
            let xy = row % seq;
            for (h, head) in values.chunks_exact_mut(hd).enumerate() {
                let table_head = if learnable {
                    h * self.num_kv_heads / num_heads
                } else {
                    0
                };
                let at = (table_head * seq + xy) * pairs..(table_head * seq + xy + 1) * pairs;
                cpu_kernels::rotate_pairs(isa, head, &tables.cos[at.clone()], &tables.sin[at]);
            }
        }
    }

    /// Scaled dot-product attention with a softmax over the positions on the board. KataGo
    /// `TransformerAttentionBlock::apply`, step 4.
    fn attend(&self, d: Dims, mask: &Mask, q: &[f32], k: &[f32], v: &[f32]) -> SizedBuf {
        let isa = Isa::detect();
        let seq = d.area();
        let (qhd, vhd) = (self.q_head_dim, self.v_head_dim);
        let (q_total, k_total) = (self.num_heads * qhd, self.num_kv_heads * qhd);
        let (v_total, out_total) = (self.num_kv_heads * vhd, self.num_heads * vhd);
        let group = self.num_heads / self.num_kv_heads;
        // A whole number of panels of keys, with those past the board masked out.
        let keys = seq.next_multiple_of(isa.nr());
        let mut out = SizedBuf::new(d.rows() * out_total);
        let mut k_packed = SizedBuf::new(cpu_kernels::packed_len(isa, qhd, keys));
        let mut v_packed = SizedBuf::new(cpu_kernels::packed_len(isa, seq, vhd));
        for n in 0..d.batch {
            let key_mask = KeyMask::new(&mask.mask[n * seq..][..seq], keys);
            let first = n * seq;
            for h in 0..self.num_heads {
                let kvh = h / group;
                if h % group == 0 {
                    let k_head = &k[first * k_total + kvh * qhd..];
                    cpu_kernels::pack_transposed(isa, qhd, seq, &mut k_packed, k_head, k_total);
                    let v_head = &v[first * v_total + kvh * vhd..];
                    cpu_kernels::pack_rows(isa, seq, vhd, &mut v_packed, v_head, v_total);
                }
                self.attend_head(
                    &key_mask,
                    (&q[first * q_total + h * qhd..], q_total),
                    (&k_packed, &v_packed),
                    (&mut out[first * out_total + h * vhd..], out_total),
                );
            }
        }
        out
    }

    /// One head's queries over the packed keys and values, a block of them at a time.
    fn attend_head(
        &self,
        mask: &KeyMask,
        (q, q_stride): (&[f32], usize),
        (k_packed, v_packed): (&[f32], &[f32]),
        (out, out_stride): (&mut [f32], usize),
    ) {
        let isa = Isa::detect();
        let (seq, keys) = (mask.seq, mask.on.len());
        #[expect(clippy::cast_precision_loss, reason = "head dims are small")]
        let scale = 1.0 / (self.q_head_dim as f32).sqrt();
        let block = QUERY_BLOCK_KERNELS * isa.mr();
        let mut scores = SizedBuf::new(block * keys);
        for start in (0..seq).step_by(block) {
            let rows = block.min(seq - start);
            // scores[qi][ki] = Q[qi] · K[ki]
            cpu_kernels::multiply(
                isa,
                Sizes {
                    rows,
                    in_channels: self.q_head_dim,
                    out_channels: keys,
                },
                (&q[start * q_stride..], q_stride),
                k_packed,
                (&mut scores, keys),
                Output::Replace,
            );
            let queries = scores.chunks_exact_mut(keys).zip(&mask.on[start..][..rows]);
            for (row, &on) in queries {
                if on == 0.0 {
                    row.fill(0.0);
                } else {
                    cpu_kernels::masked_softmax(isa, row, scale, &mask.on, &mask.bias);
                }
            }
            // out[qi] = Σ scores[qi][ki] V[ki]
            cpu_kernels::multiply(
                isa,
                Sizes {
                    rows,
                    in_channels: seq,
                    out_channels: self.v_head_dim,
                },
                (&scores, keys),
                v_packed,
                (&mut out[start * out_stride..], out_stride),
                Output::Replace,
            );
        }
    }

    /// Adds the block's output to `trunk`.
    pub(super) fn apply(&self, d: Dims, mask: &Mask, trunk: &mut [f32]) {
        let mut normed = SizedBuf::new(trunk.len());
        self.pre_ln.apply(mask, trunk, &mut normed);
        let rows = d.rows();
        let mut q = self.q_proj.apply(rows, &normed);
        let mut k = self.k_proj.apply(rows, &normed);
        let v = self.v_proj.apply(rows, &normed);
        if !matches!(self.rope, Rope::None) {
            let tables = self.tables(d);
            self.apply_rope(d, &tables, &mut q, self.num_heads);
            self.apply_rope(d, &tables, &mut k, self.num_kv_heads);
        }
        let attended = self.attend(d, mask, &q, &k, &v);
        let out = self.out_proj.apply(rows, &attended);
        add_masked(mask, &out, trunk);
    }
}

/// One board's mask over the keys, filled up to whole panels with keys off the board.
struct KeyMask {
    /// The positions of the board, before filling up.
    seq: usize,
    /// 1 on the board and 0 off it.
    on: Vec<f32>,
    /// 0 on the board and [`OFF_BOARD_BIAS`] off it.
    bias: Vec<f32>,
}

impl KeyMask {
    fn new(mask: &[f32], keys: usize) -> Self {
        let mut on: Vec<f32> = mask
            .iter()
            .map(|&m| if m == 0.0 { 0.0 } else { 1.0 })
            .collect();
        on.resize(keys, 0.0);
        let bias = on
            .iter()
            .map(|&m| if m == 0.0 { OFF_BOARD_BIAS } else { 0.0 })
            .collect();
        Self {
            seq: mask.len(),
            on,
            bias,
        }
    }
}

/// A position-wise SwiGLU feed-forward block. KataGo `TransformerFFNBlock`.
pub(super) struct FfnBlock {
    pre_ln: TransformerRmsNorm,
    linear1: MatMulLayer,
    linear_gate: MatMulLayer,
    linear2: MatMulLayer,
}

impl FfnBlock {
    pub(super) fn new(desc: &TransformerFfnDesc, p: WeightPrecision) -> Result<Self, ModelError> {
        let Some(gate) = &desc.linear_gate else {
            // KataGo's Eigen backend refuses these too.
            return Err(ModelError(
                "Non-SwiGLU transformer FFN is not yet supported in Eigen backend".to_owned(),
            ));
        };
        Ok(Self {
            pre_ln: TransformerRmsNorm::new(&desc.pre_ln),
            linear1: MatMulLayer::with(&desc.linear1, p),
            linear_gate: MatMulLayer::with(gate, p),
            linear2: MatMulLayer::with(&desc.linear2, p),
        })
    }

    /// Adds the block's output to `trunk`.
    pub(super) fn apply(&self, d: Dims, mask: &Mask, trunk: &mut [f32]) {
        let mut normed = SizedBuf::new(trunk.len());
        self.pre_ln.apply(mask, trunk, &mut normed);
        let rows = d.rows();
        let mut hidden = self.linear1.apply(rows, &normed);
        let gate = self.linear_gate.apply(rows, &normed);
        // SwiGLU: SiLU(linear1) × gate.
        cpu_kernels::silu_gate(Isa::detect(), &mut hidden, &gate);
        let out = self.linear2.apply(rows, &hidden);
        add_masked(mask, &out, trunk);
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::desc::MatMulLayerDesc;
    use super::*;

    /// Small deterministic values in [-1, 1).
    fn values(seed: u64, n: usize) -> Vec<f32> {
        let mut s = seed;
        (0..n)
            .map(|_| {
                s = s
                    .wrapping_mul(6_364_136_223_846_793_005)
                    .wrapping_add(1_442_695_040_888_963_407);
                #[expect(clippy::cast_precision_loss, reason = "test values")]
                let v = (s >> 40) as f32 / (1u64 << 24) as f32;
                v * 2.0 - 1.0
            })
            .collect()
    }

    fn mat(seed: u64, i: usize, o: usize) -> MatMulLayerDesc {
        MatMulLayerDesc {
            name: "m".to_owned(),
            in_channels: i32::try_from(i).unwrap(),
            out_channels: i32::try_from(o).unwrap(),
            weights: values(seed, i * o),
        }
    }

    fn norm(seed: u64, c: usize) -> TransformerRmsNormDesc {
        TransformerRmsNormDesc {
            name: "n".to_owned(),
            num_channels: i32::try_from(c).unwrap(),
            epsilon: 1e-6,
            weight: values(seed, c),
        }
    }

    /// A 3×2 board in a 4×3 net, so that some positions are off the board.
    fn board() -> (Dims, Mask) {
        board_in(4, 3)
    }

    /// The same 3×2 board in a net of another size, with a second board that fills the net.
    fn board_in(x_len: usize, y_len: usize) -> (Dims, Mask) {
        let d = Dims {
            batch: 2,
            x_len,
            y_len,
        };
        let on = |i: usize| i % x_len < 3 && i / x_len < 2;
        let row: Vec<f32> = (0..d.area())
            .map(|i| if on(i) { 1.0 } else { 0.0 })
            .collect();
        let mask = [row, vec![1.0; d.area()]].concat();
        let sum = vec![6.0, d.area() as f32];
        (d, Mask { mask, sum })
    }

    fn mul(x: &[f64], w: &[f32], i: usize, o: usize) -> Vec<f64> {
        x.chunks_exact(i)
            .flat_map(|row| {
                (0..o).map(move |c| (0..i).map(|k| row[k] * f64::from(w[k * o + c])).sum())
            })
            .collect()
    }

    fn rms_norm(x: &[f64], w: &[f32], mask: &[f32]) -> Vec<f64> {
        let c = w.len();
        x.chunks_exact(c)
            .zip(mask)
            .flat_map(|(row, &m)| {
                let ss: f64 = row.iter().map(|v| v * v).sum();
                let r = 1.0 / (ss / c as f64 + 1e-6).sqrt();
                row.iter()
                    .zip(w)
                    .map(move |(v, w)| if m == 0.0 { 0.0 } else { v * r * f64::from(*w) })
                    .collect::<Vec<_>>()
            })
            .collect()
    }

    /// The angle of pair `p` of KV head `kvh` at `(x, y)`, straight from the definitions.
    fn angle(
        rope: &Rope,
        kvh: usize,
        p: usize,
        pairs: usize,
        hd: usize,
        x: usize,
        y: usize,
    ) -> f64 {
        match rope {
            Rope::None => 0.0,
            Rope::Learnable(f) => {
                let i = (kvh * pairs + p) * 2;
                x as f64 * f64::from(f[i]) + y as f64 * f64::from(f[i + 1])
            }
            Rope::Fixed(theta) => {
                let half = pairs / 2;
                let (pos, q) = if p < half { (y, p) } else { (x, p - half) };
                pos as f64 / f64::from(*theta).powf((2 * q) as f64 / (hd / 2) as f64)
            }
        }
    }

    fn check_attention(rope: Rope, heads: usize, kv_heads: usize) {
        check_attention_on(board(), 4, rope, heads, kv_heads);
    }

    fn check_attention_on(
        (d, mask): (Dims, Mask),
        hd: usize,
        rope: Rope,
        heads: usize,
        kv_heads: usize,
    ) {
        let (c, vhd) = (8, 3);
        let pairs = hd / 2;
        let rope = match rope {
            Rope::Learnable(_) => Rope::Learnable(values(9, kv_heads * pairs * 2)),
            r => r,
        };
        let desc = TransformerAttentionDesc {
            name: "a".to_owned(),
            num_heads: i32::try_from(heads).unwrap(),
            num_kv_heads: i32::try_from(kv_heads).unwrap(),
            q_head_dim: i32::try_from(hd).unwrap(),
            v_head_dim: 3,
            rope: rope.clone(),
            pre_ln: norm(1, c),
            q_proj: mat(2, c, heads * hd),
            k_proj: mat(3, c, kv_heads * hd),
            v_proj: mat(4, c, kv_heads * vhd),
            out_proj: mat(5, heads * vhd, c),
        };
        let mut trunk = values(6, d.rows() * c);
        for (row, &m) in trunk.chunks_exact_mut(c).zip(&mask.mask) {
            if m == 0.0 {
                row.fill(0.0);
            }
        }
        let x: Vec<f64> = trunk.iter().map(|&v| f64::from(v)).collect();
        AttentionBlock::new(&desc, WeightPrecision::F32).apply(d, &mask, &mut trunk);

        let normed = rms_norm(&x, &desc.pre_ln.weight, &mask.mask);
        let mut q = mul(&normed, &desc.q_proj.weights, c, heads * hd);
        let mut k = mul(&normed, &desc.k_proj.weights, c, kv_heads * hd);
        let v = mul(&normed, &desc.v_proj.weights, c, kv_heads * vhd);
        let seq = d.area();
        for (buf, nh) in [(&mut q, heads), (&mut k, kv_heads)] {
            for (r, vals) in buf.chunks_exact_mut(nh * hd).enumerate() {
                let (xx, yy) = ((r % seq) % d.x_len, (r % seq) / d.x_len);
                for h in 0..nh {
                    for p in 0..pairs {
                        let a = angle(&rope, h * kv_heads / nh, p, pairs, hd, xx, yy);
                        let i = h * hd + 2 * p;
                        let (x0, x1) = (vals[i], vals[i + 1]);
                        vals[i] = x0 * a.cos() - x1 * a.sin();
                        vals[i + 1] = x0 * a.sin() + x1 * a.cos();
                    }
                }
            }
        }
        let mut att = vec![0.0f64; d.rows() * heads * vhd];
        for n in 0..d.batch {
            for h in 0..heads {
                let kvh = h / (heads / kv_heads);
                for qi in 0..seq {
                    if mask.mask[n * seq + qi] == 0.0 {
                        continue;
                    }
                    let qr = n * seq + qi;
                    let s: Vec<f64> = (0..seq)
                        .map(|ki| {
                            let kr = n * seq + ki;
                            (0..hd)
                                .map(|j| {
                                    q[qr * heads * hd + h * hd + j]
                                        * k[kr * kv_heads * hd + kvh * hd + j]
                                })
                                .sum::<f64>()
                                / (hd as f64).sqrt()
                        })
                        .collect();
                    let on = |ki: usize| mask.mask[n * seq + ki] != 0.0;
                    let max = (0..seq)
                        .filter(|&ki| on(ki))
                        .map(|ki| s[ki])
                        .fold(f64::MIN, f64::max);
                    let e: Vec<f64> = (0..seq)
                        .map(|ki| if on(ki) { (s[ki] - max).exp() } else { 0.0 })
                        .collect();
                    let total: f64 = e.iter().sum();
                    for j in 0..vhd {
                        att[qr * heads * vhd + h * vhd + j] = (0..seq)
                            .map(|ki| {
                                e[ki] / total * v[(n * seq + ki) * kv_heads * vhd + kvh * vhd + j]
                            })
                            .sum();
                    }
                }
            }
        }
        let out = mul(&att, &desc.out_proj.weights, heads * vhd, c);
        for (i, got) in trunk.iter().enumerate() {
            let expected = x[i] + out[i] * f64::from(mask.mask[i / c]);
            assert!(
                (f64::from(*got) - expected).abs() < 1e-4,
                "{i}: {got} {expected}"
            );
        }
    }

    #[test]
    fn attention_with_learned_rope_matches_the_definition() {
        check_attention(Rope::Learnable(Vec::new()), 2, 2);
    }

    /// More positions than the queries handled at once, as on a real board.
    #[test]
    fn attention_over_many_blocks_of_queries_matches_the_definition() {
        check_attention_on(board_in(13, 11), 4, Rope::Learnable(Vec::new()), 2, 1);
    }

    /// The channel left over from the pairs is not turned; a head of one channel has none.
    #[test]
    fn attention_with_odd_head_dims_matches_the_definition() {
        for hd in [5, 1] {
            check_attention_on(board(), hd, Rope::Learnable(Vec::new()), 2, 2);
        }
    }

    #[test]
    fn attention_with_fewer_kv_heads_matches_the_definition() {
        check_attention(Rope::Learnable(Vec::new()), 4, 2);
    }

    #[test]
    fn attention_with_fixed_rope_matches_the_definition() {
        check_attention(Rope::Fixed(100.0), 2, 1);
    }

    #[test]
    fn attention_without_rope_matches_the_definition() {
        check_attention(Rope::None, 2, 2);
    }

    #[test]
    fn ffn_matches_the_definition() {
        let (c, f) = (6, 5);
        let desc = TransformerFfnDesc {
            name: "f".to_owned(),
            num_channels: 6,
            ffn_channels: 5,
            pre_ln: norm(1, c),
            linear1: mat(2, c, f),
            linear_gate: Some(mat(3, c, f)),
            linear2: mat(4, f, c),
        };
        let (d, mask) = board();
        let mut trunk = values(5, d.rows() * c);
        let x: Vec<f64> = trunk.iter().map(|&v| f64::from(v)).collect();
        FfnBlock::new(&desc, WeightPrecision::F32)
            .unwrap()
            .apply(d, &mask, &mut trunk);
        let normed = rms_norm(&x, &desc.pre_ln.weight, &mask.mask);
        let a = mul(&normed, &desc.linear1.weights, c, f);
        let g = mul(&normed, &desc.linear_gate.as_ref().unwrap().weights, c, f);
        let hidden: Vec<f64> = a
            .iter()
            .zip(&g)
            .map(|(a, g)| a / (1.0 + (-a).exp()) * g)
            .collect();
        let out = mul(&hidden, &desc.linear2.weights, f, c);
        for (i, got) in trunk.iter().enumerate() {
            let expected = x[i] + out[i] * f64::from(mask.mask[i / c]);
            assert!(
                (f64::from(*got) - expected).abs() < 1e-4,
                "{i}: {got} {expected}"
            );
        }
    }

    #[test]
    fn ffn_without_swiglu_is_refused_as_katago_eigen_does() {
        let desc = TransformerFfnDesc {
            name: "f".to_owned(),
            num_channels: 2,
            ffn_channels: 2,
            pre_ln: norm(1, 2),
            linear1: mat(2, 2, 2),
            linear_gate: None,
            linear2: mat(4, 2, 2),
        };
        assert!(FfnBlock::new(&desc, WeightPrecision::F32).is_err());
    }

    #[test]
    fn trunk_tip_rms_norm_matches_the_definition() {
        let c = 3;
        let (d, mask) = board();
        let input = values(7, d.rows() * c);
        for spatial in [false, true] {
            let desc = RmsNormLayerDesc {
                name: "t".to_owned(),
                num_channels: 3,
                epsilon: 1e-5,
                spatial,
                gamma: values(8, c),
                beta: values(9, c),
            };
            let mut out = vec![0.0; input.len()];
            RmsNorm::new(&desc, Activation::Silu).apply(d, &mask, &input, &mut out);
            for n in 0..d.batch {
                let rows = n * d.area()..(n + 1) * d.area();
                let on: Vec<usize> = rows.clone().filter(|&r| mask.mask[r] != 0.0).collect();
                let ss = |rs: &[usize]| -> f64 {
                    rs.iter()
                        .flat_map(|&r| &input[r * c..(r + 1) * c])
                        .map(|&v| f64::from(v) * f64::from(v))
                        .sum::<f64>()
                        / (rs.len() * c) as f64
                };
                for r in rows {
                    for ch in 0..c {
                        let expected = if mask.mask[r] == 0.0 {
                            0.0
                        } else {
                            let mean = if spatial { ss(&on) } else { ss(&[r]) };
                            let v = f64::from(input[r * c + ch]) / (mean + 1e-5).sqrt()
                                * f64::from(desc.gamma[ch])
                                + f64::from(desc.beta[ch]);
                            v / (1.0 + (-v).exp())
                        };
                        let got = f64::from(out[r * c + ch]);
                        assert!(
                            (got - expected).abs() < 1e-5,
                            "{spatial} {r} {ch}: {got} {expected}"
                        );
                    }
                }
            }
        }
    }
}
