//! KataGo's own Metal backend, its MPSGraph path (`metallayers.swift` and the MPSGraph part
//! of `metalbackend.swift`, KataGo 1.18.1), in Rust: the net as one MPSGraph in f32 and NCHW.
//! The Core ML (Neural Engine) path is not ported (DIFFERENCES.md).
//!
//! The graph is built through [`Ops`], so the same building code makes an MPSGraph on Apple's
//! systems (`device`) and computes the graph on the CPU in the tests (`cpu`), where there is
//! no Apple GPU.

#[cfg(test)]
mod cpu;
#[cfg(target_vendor = "apple")]
mod device;
#[cfg(test)]
mod tests;

#[cfg(target_vendor = "apple")]
pub(crate) use device::MpsGraph;

#[cfg(not(target_vendor = "apple"))]
use crate::nn::backend::{Backend, BackendError, BatchPolicy, NetInput, NetOutput};

use crate::nn::desc::{
    Activation, ActivationLayerDesc, BatchNormLayerDesc, Block, ConvLayerDesc,
    GlobalPoolingResidualBlockDesc, MatBiasLayerDesc, MatMulLayerDesc, ModelDesc,
    NestedBottleneckResidualBlockDesc, ResidualBlockDesc, RmsNormLayerDesc, Rope,
    SgfMetadataEncoderDesc, TransformerAttentionDesc, TransformerFfnDesc, TransformerRmsNormDesc,
    TrunkTip,
};

/// A function of one tensor, elementwise.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Unary {
    Relu,
    Sigmoid,
    Square,
    Sqrt,
    Exp,
    Log,
    Tanh,
}

/// A function of two tensors, elementwise with broadcasting.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Binary {
    Add,
    Sub,
    Mul,
    Div,
    Min,
}

/// A reduction over axes, keeping them with size 1 (as MPSGraph's reductions do).
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Reduce {
    Sum,
    Max,
}

/// The graph's inputs.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Input {
    /// `[batch, channels, y, x]`.
    Spatial,
    /// `[batch, channels, 1, 1]`.
    Global,
    /// `[batch, channels, 1, 1]`.
    Meta,
    /// `[batch, 1, y, x]`: the spatial input's channel 0.
    Mask,
}

/// The MPSGraph operations KataGo's Metal backend uses. A shape's `-1` is the batch (in
/// `input`) or the size left over (in `reshape`). All tensors are f32 but the result of
/// `less`, which only `select` takes.
pub(crate) trait Ops {
    /// A tensor of the graph.
    type T: Clone;
    /// `placeholder`.
    fn input(&mut self, which: Input, shape: &[isize]) -> Self::T;
    /// `constant(data, shape)`.
    fn constant(&mut self, data: &[f32], shape: &[usize]) -> Self::T;
    /// `constant(scalar)`.
    fn scalar(&mut self, value: f64) -> Self::T;
    /// `convolution2D` with stride 1, no dilation, `TF_SAME` padding, NCHW data and OIHW
    /// weights.
    fn conv2d(&mut self, x: &Self::T, weights: &Self::T) -> Self::T;
    /// The elementwise functions of one tensor.
    fn unary(&mut self, op: Unary, x: &Self::T) -> Self::T;
    /// The elementwise functions of two tensors.
    fn binary(&mut self, op: Binary, a: &Self::T, b: &Self::T) -> Self::T;
    /// `lessThan`.
    fn less(&mut self, a: &Self::T, b: &Self::T) -> Self::T;
    /// `select(predicate, trueTensor, falseTensor)`.
    fn select(&mut self, predicate: &Self::T, t: &Self::T, f: &Self::T) -> Self::T;
    /// `matrixMultiplication`, batched over the leading axes.
    fn matmul(&mut self, a: &Self::T, b: &Self::T) -> Self::T;
    /// `reshape`.
    fn reshape(&mut self, x: &Self::T, shape: &[isize]) -> Self::T;
    /// `transpose(permutation)`.
    fn transpose(&mut self, x: &Self::T, perm: &[usize]) -> Self::T;
    /// `reductionSum` and `reductionMaximum`.
    fn reduce(&mut self, op: Reduce, x: &Self::T, axes: &[usize]) -> Self::T;
    /// `concatTensors`.
    fn concat(&mut self, xs: &[Self::T], axis: usize) -> Self::T;
    /// `sliceTensor`.
    fn slice(&mut self, x: &Self::T, axis: usize, start: usize, len: usize) -> Self::T;
    /// `softMax`.
    fn softmax(&mut self, x: &Self::T, axis: usize) -> Self::T;
}

/// The graph's outputs, as `MPSGraphModelHandle.targetTensors`.
pub(crate) struct Outputs<T> {
    /// `[batch, policy channels, y, x]`.
    pub policy: T,
    /// `[batch, policy channels]`.
    pub pass: T,
    /// `[batch, 3]`.
    pub value: T,
    /// `[batch, score value channels]`.
    pub score: T,
    /// `[batch, 1, y, x]`.
    pub ownership: T,
}

/// The value head's value, score value and ownership.
type ValueOutputs<T> = (T, T, T);

/// Builds the graph of a net, holding the mask and the values computed from it.
/// `metallayers.swift`.
struct Builder<'o, O: Ops> {
    o: &'o mut O,
    nn_x: usize,
    nn_y: usize,
    mask: O::T,
    mask_sum: O::T,
    mask_sum_sqrt_s14_m01: O::T,
}

/// Converts a channel count from the model file.
fn n(c: i32) -> usize {
    usize::try_from(c).unwrap_or(0)
}

/// Converts a size to a shape's entry.
fn s(c: usize) -> isize {
    isize::try_from(c).unwrap_or(isize::MAX)
}

/// Builds the whole net for `nn_x × nn_y` boards. `MPSGraphModelHandle.init` with
/// `optimizeIdentityMask` false.
///
/// # Errors
///
/// The net has a layer KataGo's Metal backend refuses: Mish scale 8, a transformer FFN
/// without SwiGLU, or a dilated convolution.
pub(crate) fn build<O: Ops>(
    o: &mut O,
    desc: &ModelDesc,
    nn_x: usize,
    nn_y: usize,
) -> Result<Outputs<O::T>, String> {
    check_activations(desc)?;
    let (sx, sy) = (s(nn_x), s(nn_y));
    let input = o.input(Input::Spatial, &[-1, s(n(desc.num_input_channels)), sy, sx]);
    let global = o.input(
        Input::Global,
        &[-1, s(n(desc.num_input_global_channels)), 1, 1],
    );
    let meta = (desc.num_input_meta_channels > 0)
        .then(|| o.input(Input::Meta, &[-1, s(n(desc.num_input_meta_channels)), 1, 1]));
    let mask = o.input(Input::Mask, &[-1, 1, sy, sx]);
    // MaskSumLayer, MaskSumSqrtS14M01Layer and MaskSumSqrtS14M01SquareS01Layer.
    let mask_sum = o.reduce(Reduce::Sum, &mask, &[2, 3]);
    let sqrt = o.unary(Unary::Sqrt, &mask_sum);
    let fourteen = o.scalar(14.0);
    let tenth = o.scalar(0.1);
    let sub = o.binary(Binary::Sub, &sqrt, &fourteen);
    let mask_sum_sqrt_s14_m01 = o.binary(Binary::Mul, &sub, &tenth);
    let sq = o.unary(Unary::Square, &mask_sum_sqrt_s14_m01);
    let mask_sum_sqrt_s14_m01_square_s01 = o.binary(Binary::Sub, &sq, &tenth);
    let mut b = Builder {
        o,
        nn_x,
        nn_y,
        mask,
        mask_sum,
        mask_sum_sqrt_s14_m01,
    };
    let trunk = b.trunk(desc, &input, &global, meta.as_ref())?;
    let (policy, pass) = b.policy_head(desc, &trunk)?;
    let (value, score, ownership) =
        b.value_head(desc, &trunk, &mask_sum_sqrt_s14_m01_square_s01)?;
    Ok(Outputs {
        policy,
        pass,
        value,
        score,
        ownership,
    })
}

/// Refuses what `metalbackend.cpp` `activationLayerDescToSwift` refuses: Mish scale 8 (the
/// MPSGraph Mish assumes f32 without the scale).
fn check_activations(desc: &ModelDesc) -> Result<(), String> {
    fn blocks(bs: &[Block], acts: &mut Vec<Activation>) {
        for b in bs {
            match b {
                Block::Ordinary(r) => {
                    acts.extend([r.pre_activation.activation, r.mid_activation.activation]);
                }
                Block::GlobalPooling(g) => acts.extend([
                    g.pre_activation.activation,
                    g.gpool_activation.activation,
                    g.mid_activation.activation,
                ]),
                Block::NestedBottleneck(nb) => {
                    acts.extend([nb.pre_activation.activation, nb.post_activation.activation]);
                    blocks(&nb.blocks, acts);
                }
                Block::TransformerAttention(_) | Block::TransformerFfn(_) => {}
            }
        }
    }
    let t = &desc.trunk;
    let p = &desc.policy_head;
    let v = &desc.value_head;
    let mut acts = vec![
        t.trunk_tip_activation.activation,
        p.g1_activation.activation,
        p.p1_activation.activation,
        v.v1_activation.activation,
        v.v2_activation.activation,
    ];
    acts.extend(p.pass_activation.as_ref().map(|a| a.activation));
    if let Some(m) = &t.sgf_metadata_encoder {
        acts.extend([m.act1.activation, m.act2.activation]);
    }
    blocks(&t.blocks, &mut acts);
    if acts.contains(&Activation::MishScale8) {
        return Err(format!(
            "{}: ACTIVATION_MISH_SCALE8 is not supported by the Metal backend",
            desc.name
        ));
    }
    Ok(())
}

impl<O: Ops> Builder<'_, O> {
    /// `ConvLayer`.
    fn conv(&mut self, x: &O::T, d: &ConvLayerDesc) -> Result<O::T, String> {
        if d.dilation_x != 1 || d.dilation_y != 1 {
            return Err(format!(
                "{}: a dilated convolution is not supported by the Metal backend",
                d.name
            ));
        }
        let w = self.o.constant(
            &d.weights,
            &[
                n(d.out_channels),
                n(d.in_channels),
                n(d.conv_y_size),
                n(d.conv_x_size),
            ],
        );
        Ok(self.o.conv2d(x, &w))
    }

    /// `BatchNormLayer`: the merged scale and bias, then the mask.
    fn bn(&mut self, x: &O::T, d: &BatchNormLayerDesc) -> O::T {
        let shape = [1, n(d.num_channels), 1, 1];
        let scale = self.o.constant(&d.merged_scale, &shape);
        let bias = self.o.constant(&d.merged_bias, &shape);
        let scaled = self.o.binary(Binary::Mul, x, &scale);
        let normalized = self.o.binary(Binary::Add, &scaled, &bias);
        self.o.binary(Binary::Mul, &normalized, &self.mask)
    }

    /// `ActivationLayer`, with `MPSGraph.mish` and `MPSGraph.silu`.
    fn act(&mut self, x: &O::T, a: Activation) -> O::T {
        let o = &mut *self.o;
        match a {
            Activation::Relu => o.unary(Unary::Relu, x),
            Activation::Mish | Activation::MishScale8 => {
                // x * tanh(softplus(x)), softplus(x) = x past 20 (f32).
                let threshold = o.scalar(20.0);
                let min = o.binary(Binary::Min, x, &threshold);
                let exp = o.unary(Unary::Exp, &min);
                let one = o.scalar(1.0);
                let add = o.binary(Binary::Add, &exp, &one);
                let log = o.unary(Unary::Log, &add);
                let less = o.less(x, &threshold);
                let softplus = o.select(&less, &log, x);
                let tanh = o.unary(Unary::Tanh, &softplus);
                o.binary(Binary::Mul, x, &tanh)
            }
            Activation::Silu => {
                let sig = o.unary(Unary::Sigmoid, x);
                o.binary(Binary::Mul, x, &sig)
            }
            Activation::Identity => x.clone(),
        }
    }

    /// `BatchNormLayer` then `ActivationLayer`.
    fn bn_act(&mut self, x: &O::T, bn: &BatchNormLayerDesc, a: &ActivationLayerDesc) -> O::T {
        let y = self.bn(x, bn);
        self.act(&y, a.activation)
    }

    /// `MatMulLayer`: `x` as `[-1, in]` times the `[in, out]` weights.
    fn matmul(&mut self, x: &O::T, d: &MatMulLayerDesc) -> O::T {
        let w = self
            .o
            .constant(&d.weights, &[n(d.in_channels), n(d.out_channels)]);
        let x = self.o.reshape(x, &[-1, s(n(d.in_channels))]);
        self.o.matmul(&x, &w)
    }

    /// `MatBiasLayer`.
    fn mat_bias(&mut self, x: &O::T, d: &MatBiasLayerDesc) -> O::T {
        let w = self.o.constant(&d.weights, &[1, n(d.num_channels)]);
        self.o.binary(Binary::Add, x, &w)
    }

    /// `AddNCBiasLayer`: a `[batch, c]` bias added at every position.
    fn add_nc_bias(&mut self, x: &O::T, bias: &O::T, c: usize) -> O::T {
        let bias = self.o.reshape(bias, &[-1, s(c), 1, 1]);
        self.o.binary(Binary::Add, x, &bias)
    }

    /// The mean over the board and the mean scaled by the board's size, the first two
    /// channel groups of both pooling layers.
    fn means(&mut self, x: &O::T) -> (O::T, O::T) {
        let sum = self.o.reduce(Reduce::Sum, x, &[2, 3]);
        let mean = self.o.binary(Binary::Div, &sum, &self.mask_sum);
        let mean_mask = self
            .o
            .binary(Binary::Mul, &mean, &self.mask_sum_sqrt_s14_m01);
        (mean, mean_mask)
    }

    /// `GlobalPoolingLayer`: mean, scaled mean, and the max over the board (positions off
    /// the board lowered by 1).
    fn gpool(&mut self, x: &O::T) -> O::T {
        let (mean, mean_mask) = self.means(x);
        let one = self.o.scalar(1.0);
        let mask_m1 = self.o.binary(Binary::Sub, &self.mask, &one);
        let added = self.o.binary(Binary::Add, x, &mask_m1);
        let max = self.o.reduce(Reduce::Max, &added, &[2, 3]);
        self.o.concat(&[mean, mean_mask, max], 1)
    }

    /// `GlobalPoolingValueLayer`.
    fn gpool_value(&mut self, x: &O::T, mask_sum_sqrt_s14_m01_square_s01: &O::T) -> O::T {
        let (mean, mean_mask) = self.means(x);
        let mean_square = self
            .o
            .binary(Binary::Mul, &mean, mask_sum_sqrt_s14_m01_square_s01);
        self.o.concat(&[mean, mean_mask, mean_square], 1)
    }

    /// `ResidualBlock`.
    fn residual(&mut self, x: &O::T, d: &ResidualBlockDesc) -> Result<O::T, String> {
        let a = self.bn_act(x, &d.pre_bn, &d.pre_activation);
        let r = self.conv(&a, &d.regular_conv)?;
        let m = self.bn_act(&r, &d.mid_bn, &d.mid_activation);
        let f = self.conv(&m, &d.final_conv)?;
        Ok(self.o.binary(Binary::Add, x, &f))
    }

    /// `GlobalPoolingResidualBlock`.
    fn gpool_block(
        &mut self,
        x: &O::T,
        d: &GlobalPoolingResidualBlockDesc,
    ) -> Result<O::T, String> {
        let a = self.bn_act(x, &d.pre_bn, &d.pre_activation);
        let r = self.conv(&a, &d.regular_conv)?;
        let g = self.conv(&a, &d.gpool_conv)?;
        let g = self.bn_act(&g, &d.gpool_bn, &d.gpool_activation);
        let pooled = self.gpool(&g);
        let bias = self.matmul(&pooled, &d.gpool_to_bias_mul);
        let added = self.add_nc_bias(&r, &bias, n(d.gpool_to_bias_mul.out_channels));
        let m = self.bn_act(&added, &d.mid_bn, &d.mid_activation);
        let f = self.conv(&m, &d.final_conv)?;
        Ok(self.o.binary(Binary::Add, x, &f))
    }

    /// `NestedBottleneckResidualBlock`.
    fn nested(&mut self, x: &O::T, d: &NestedBottleneckResidualBlockDesc) -> Result<O::T, String> {
        let a = self.bn_act(x, &d.pre_bn, &d.pre_activation);
        let p = self.conv(&a, &d.pre_conv)?;
        let inner = self.blocks(&p, &d.blocks)?;
        let m = self.bn_act(&inner, &d.post_bn, &d.post_activation);
        let f = self.conv(&m, &d.post_conv)?;
        Ok(self.o.binary(Binary::Add, x, &f))
    }

    /// `BlockStack`.
    fn blocks(&mut self, x: &O::T, blocks: &[Block]) -> Result<O::T, String> {
        let mut x = x.clone();
        for b in blocks {
            x = match b {
                Block::Ordinary(d) => self.residual(&x, d)?,
                Block::GlobalPooling(d) => self.gpool_block(&x, d)?,
                Block::NestedBottleneck(d) => self.nested(&x, d)?,
                Block::TransformerAttention(d) => self.attention(&x, d),
                Block::TransformerFfn(d) => self.ffn(&x, d)?,
            };
        }
        Ok(x)
    }

    /// `TransformerRMSNormLayer`: over the channels at each position, then the mask.
    fn transformer_rms_norm(&mut self, x: &O::T, d: &TransformerRmsNormDesc) -> O::T {
        let c = n(d.num_channels);
        let o = &mut *self.o;
        let sq = o.unary(Unary::Square, x);
        let sum_sq = o.reduce(Reduce::Sum, &sq, &[1]);
        let inv_c = o.scalar(1.0 / c as f64);
        let mean_sq = o.binary(Binary::Mul, &sum_sq, &inv_c);
        let eps = o.scalar(f64::from(d.epsilon));
        let plus = o.binary(Binary::Add, &mean_sq, &eps);
        let denom = o.unary(Unary::Sqrt, &plus);
        let normalized = o.binary(Binary::Div, x, &denom);
        let w = o.constant(&d.weight, &[1, c, 1, 1]);
        let scaled = o.binary(Binary::Mul, &normalized, &w);
        o.binary(Binary::Mul, &scaled, &self.mask)
    }

    /// `TrunkRMSNormLayer`, the trunk tip's RMSNorm with its activation.
    fn trunk_rms_norm(&mut self, x: &O::T, d: &RmsNormLayerDesc, a: Activation) -> O::T {
        let c = n(d.num_channels);
        let mask = self.mask.clone();
        let o = &mut *self.o;
        let masked = o.binary(Binary::Mul, x, &mask);
        let sq = o.unary(Unary::Square, &masked);
        let mean_sq = if d.spatial {
            let sum_sq = o.reduce(Reduce::Sum, &sq, &[1, 2, 3]);
            let count = o.reduce(Reduce::Sum, &mask, &[1, 2, 3]);
            let c = o.scalar(c as f64);
            let total = o.binary(Binary::Mul, &count, &c);
            o.binary(Binary::Div, &sum_sq, &total)
        } else {
            let sum_sq = o.reduce(Reduce::Sum, &sq, &[1]);
            let inv_c = o.scalar(1.0 / c as f64);
            o.binary(Binary::Mul, &sum_sq, &inv_c)
        };
        let eps = o.scalar(f64::from(d.epsilon));
        let plus = o.binary(Binary::Add, &mean_sq, &eps);
        let denom = o.unary(Unary::Sqrt, &plus);
        let normalized = o.binary(Binary::Div, x, &denom);
        let gamma = o.constant(&d.gamma, &[1, c, 1, 1]);
        let beta = o.constant(&d.beta, &[1, c, 1, 1]);
        let scaled = o.binary(Binary::Mul, &normalized, &gamma);
        let shifted = o.binary(Binary::Add, &scaled, &beta);
        let activated = self.act(&shifted, a);
        self.o.binary(Binary::Mul, &activated, &self.mask)
    }

    /// `[batch, c, y, x]` as `[batch × y × x, c]`, for the transformer's linear layers.
    fn rows_of(&mut self, x: &O::T) -> O::T {
        self.o.transpose(x, &[0, 2, 3, 1])
    }

    /// `[batch × y × x, c]` back to `[batch, c, y, x]`, masked and added to `source`: the
    /// end of both transformer blocks.
    fn masked_residual(&mut self, source: &O::T, rows: &O::T, c: usize) -> O::T {
        let nhwc = self
            .o
            .reshape(rows, &[-1, s(self.nn_y), s(self.nn_x), s(c)]);
        let nchw = self.o.transpose(&nhwc, &[0, 3, 1, 2]);
        let masked = self.o.binary(Binary::Mul, &nchw, &self.mask);
        self.o.binary(Binary::Add, source, &masked)
    }

    /// `TransformerFFNBlock`: SwiGLU only, as KataGo's Metal backend.
    fn ffn(&mut self, x: &O::T, d: &TransformerFfnDesc) -> Result<O::T, String> {
        let Some(gate_desc) = &d.linear_gate else {
            return Err(format!(
                "{}: non-SwiGLU transformer FFN not supported in Metal backend",
                d.name
            ));
        };
        let normed = self.transformer_rms_norm(x, &d.pre_ln);
        let rows = self.rows_of(&normed);
        let a = self.matmul(&rows, &d.linear1);
        let gate = self.matmul(&rows, gate_desc);
        let sig = self.o.unary(Unary::Sigmoid, &a);
        let silu = self.o.binary(Binary::Mul, &a, &sig);
        let h = self.o.binary(Binary::Mul, &silu, &gate);
        let out = self.matmul(&h, &d.linear2);
        Ok(self.masked_residual(x, &out, n(d.num_channels)))
    }

    /// `TransformerAttentionBlock`.
    fn attention(&mut self, x: &O::T, d: &TransformerAttentionDesc) -> O::T {
        let (heads, kv_heads) = (n(d.num_heads), n(d.num_kv_heads));
        let (qhd, vhd) = (n(d.q_head_dim), n(d.v_head_dim));
        let seq = self.nn_x * self.nn_y;
        let normed = self.transformer_rms_norm(x, &d.pre_ln);
        let rows = self.rows_of(&normed);
        let q = self.matmul(&rows, &d.q_proj);
        let k = self.matmul(&rows, &d.k_proj);
        let v = self.matmul(&rows, &d.v_proj);
        let mut qh = self.heads_of(&q, seq, heads, qhd);
        let mut kh = self.heads_of(&k, seq, kv_heads, qhd);
        let vh = self.heads_of(&v, seq, kv_heads, vhd);
        if !matches!(d.rope, Rope::None) {
            let pairs = qhd / 2;
            let (q_cos, q_sin) = self.rope_tables(d, heads, pairs, |h| h * kv_heads / heads);
            let (k_cos, k_sin) = self.rope_tables(d, kv_heads, pairs, |h| h);
            qh = self.apply_rope(&qh, &q_cos, &q_sin, heads, pairs);
            kh = self.apply_rope(&kh, &k_cos, &k_sin, kv_heads, pairs);
        }
        let (kh, vh) = if kv_heads == heads {
            (kh, vh)
        } else {
            let group = heads / kv_heads;
            (
                self.repeat_kv_heads(&kh, kv_heads, group),
                self.repeat_kv_heads(&vh, kv_heads, group),
            )
        };
        let o = &mut *self.o;
        let kt = o.transpose(&kh, &[0, 1, 3, 2]);
        let scores = o.matmul(&qh, &kt);
        let scale = o.scalar(1.0 / (qhd as f64).sqrt());
        let scores = o.binary(Binary::Mul, &scores, &scale);
        // Keys off the board get (mask - 1) × 1e9 before the softmax (safe in f32 only).
        let mask_seq = o.reshape(&self.mask, &[-1, 1, 1, s(seq)]);
        let one = o.scalar(1.0);
        let big = o.scalar(1.0e9);
        let m1 = o.binary(Binary::Sub, &mask_seq, &one);
        let key_bias = o.binary(Binary::Mul, &m1, &big);
        let scores = o.binary(Binary::Add, &scores, &key_bias);
        let attn = o.softmax(&scores, 3);
        let out = o.matmul(&attn, &vh);
        let heads_last = o.transpose(&out, &[0, 2, 1, 3]);
        let flat = o.reshape(&heads_last, &[-1, s(heads * vhd)]);
        let proj = self.matmul(&flat, &d.out_proj);
        self.masked_residual(x, &proj, n(d.out_proj.out_channels))
    }

    /// `[batch × seq, heads × dim]` as `[batch, heads, seq, dim]`. `toHeads`.
    fn heads_of(&mut self, x: &O::T, seq: usize, heads: usize, dim: usize) -> O::T {
        let r = self.o.reshape(x, &[-1, s(seq), s(heads), s(dim)]);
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

    /// Rotates each pair of a `[batch, heads, seq, 2 × pairs]` tensor. `applyRope`.
    fn apply_rope(&mut self, x: &O::T, cos: &O::T, sin: &O::T, heads: usize, pairs: usize) -> O::T {
        let seq = s(self.nn_x * self.nn_y);
        let (h, p) = (s(heads), s(pairs));
        let o = &mut *self.o;
        let x_pairs = o.reshape(x, &[-1, h, seq, p, 2]);
        let even_shape = [-1, h, seq, p];
        let e = o.slice(&x_pairs, 4, 0, 1);
        let x_even = o.reshape(&e, &even_shape);
        let od = o.slice(&x_pairs, 4, 1, 1);
        let x_odd = o.reshape(&od, &even_shape);
        let ec = o.binary(Binary::Mul, &x_even, cos);
        let os = o.binary(Binary::Mul, &x_odd, sin);
        let out_even = o.binary(Binary::Sub, &ec, &os);
        let es = o.binary(Binary::Mul, &x_even, sin);
        let oc = o.binary(Binary::Mul, &x_odd, cos);
        let out_odd = o.binary(Binary::Add, &es, &oc);
        let five = [-1, h, seq, p, 1];
        let out_even = o.reshape(&out_even, &five);
        let out_odd = o.reshape(&out_odd, &five);
        let stacked = o.concat(&[out_even, out_odd], 4);
        o.reshape(&stacked, &[-1, h, seq, p * 2])
    }

    /// The cos and sin tables `[1, heads, seq, pairs]` of a block's RoPE, head `h` using the
    /// frequencies of KV head `kv_of(h)`. `makeRopeTables`.
    fn rope_tables(
        &mut self,
        d: &TransformerAttentionDesc,
        heads: usize,
        pairs: usize,
        kv_of: impl Fn(usize) -> usize,
    ) -> (O::T, O::T) {
        let seq = self.nn_x * self.nn_y;
        let mut cos = vec![0.0f32; heads * seq * pairs];
        let mut sin = vec![0.0f32; heads * seq * pairs];
        let pairs_per_dim = pairs / 2;
        let dim_half = n(d.q_head_dim) / 2;
        for h in 0..heads {
            let kvh = kv_of(h);
            for xy in 0..seq {
                let (y, x) = ((xy / self.nn_x) as f32, (xy % self.nn_x) as f32);
                for p in 0..pairs {
                    let angle = match &d.rope {
                        Rope::Learnable(freqs) => {
                            let i = (kvh * pairs + p) * 2;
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
                    };
                    let i = (h * seq + xy) * pairs + p;
                    cos[i] = angle.cos();
                    sin[i] = angle.sin();
                }
            }
        }
        let shape = [1, heads, seq, pairs];
        (self.o.constant(&cos, &shape), self.o.constant(&sin, &shape))
    }

    /// `SGFMetadataEncoder`.
    fn meta_encoder(&mut self, meta: &O::T, d: &SgfMetadataEncoderDesc) -> O::T {
        let x = self.matmul(meta, &d.mul1);
        let x = self.mat_bias(&x, &d.bias1);
        let x = self.act(&x, d.act1.activation);
        let x = self.matmul(&x, &d.mul2);
        let x = self.mat_bias(&x, &d.bias2);
        let x = self.act(&x, d.act2.activation);
        self.matmul(&x, &d.mul3)
    }

    /// `Trunk`.
    fn trunk(
        &mut self,
        desc: &ModelDesc,
        input: &O::T,
        global: &O::T,
        meta: Option<&O::T>,
    ) -> Result<O::T, String> {
        let t = &desc.trunk;
        let c = n(t.initial_mat_mul.out_channels);
        let conv = self.conv(input, &t.initial_conv)?;
        let gbias = self.matmul(global, &t.initial_mat_mul);
        let mut x = self.add_nc_bias(&conv, &gbias, c);
        if let (Some(meta), Some(enc)) = (meta, &t.sgf_metadata_encoder)
            && enc.num_input_meta_channels > 0
        {
            let encoded = self.meta_encoder(meta, enc);
            x = self.add_nc_bias(&x, &encoded, c);
        }
        let x = self.blocks(&x, &t.blocks)?;
        Ok(match &t.trunk_tip {
            TrunkTip::RmsNorm(d) => self.trunk_rms_norm(&x, d, t.trunk_tip_activation.activation),
            TrunkTip::BatchNorm(bn) => self.bn_act(&x, bn, &t.trunk_tip_activation),
        })
    }

    /// `PolicyHead`: the policy and pass logits.
    fn policy_head(&mut self, desc: &ModelDesc, trunk: &O::T) -> Result<(O::T, O::T), String> {
        let d = &desc.policy_head;
        let p1 = self.conv(trunk, &d.p1_conv)?;
        let g1 = self.conv(trunk, &d.g1_conv)?;
        let g1 = self.bn_act(&g1, &d.g1_bn, &d.g1_activation);
        let pooled = self.gpool(&g1);
        let bias = self.matmul(&pooled, &d.gpool_to_bias_mul);
        let added = self.add_nc_bias(&p1, &bias, n(d.gpool_to_bias_mul.out_channels));
        let p1 = self.bn_act(&added, &d.p1_bn, &d.p1_activation);
        let policy = self.conv(&p1, &d.p2_conv)?;
        let pass = self.matmul(&pooled, &d.gpool_to_pass_mul);
        let pass = match (
            &d.gpool_to_pass_bias,
            &d.pass_activation,
            &d.gpool_to_pass_mul2,
        ) {
            (Some(bias), Some(act), Some(mul2)) => {
                let x = self.mat_bias(&pass, bias);
                let x = self.act(&x, act.activation);
                self.matmul(&x, mul2)
            }
            _ => pass,
        };
        Ok((policy, pass))
    }

    /// `ValueHead`: the value, score value and ownership.
    fn value_head(
        &mut self,
        desc: &ModelDesc,
        trunk: &O::T,
        mask_sum_sqrt_s14_m01_square_s01: &O::T,
    ) -> Result<ValueOutputs<O::T>, String> {
        let d = &desc.value_head;
        let v1 = self.conv(trunk, &d.v1_conv)?;
        let v1 = self.bn_act(&v1, &d.v1_bn, &d.v1_activation);
        let mean = self.gpool_value(&v1, mask_sum_sqrt_s14_m01_square_s01);
        let v2 = self.matmul(&mean, &d.v2_mul);
        let v2 = self.mat_bias(&v2, &d.v2_bias);
        let v2 = self.act(&v2, d.v2_activation.activation);
        let v3 = self.matmul(&v2, &d.v3_mul);
        let value = self.mat_bias(&v3, &d.v3_bias);
        let sv3 = self.matmul(&v2, &d.sv3_mul);
        let score = self.mat_bias(&sv3, &d.sv3_bias);
        let ownership = self.conv(&v1, &d.v_ownership_conv)?;
        Ok((value, score, ownership))
    }
}

/// The spatial input from the evaluator's NHWC to NCHW, and its channel 0, the mask:
/// `[batch, c, hw]` and `[batch, hw]`.
pub(crate) fn to_nchw(spatial: &[f32], batch: usize, c: usize, hw: usize) -> (Vec<f32>, Vec<f32>) {
    let mut nchw = vec![0.0; batch * c * hw];
    for b in 0..batch {
        for pos in 0..hw {
            for ch in 0..c {
                nchw[(b * c + ch) * hw + pos] = spatial[(b * hw + pos) * c + ch];
            }
        }
    }
    let mask = (0..batch * hw).map(|i| spatial[i * c]).collect();
    (nchw, mask)
}

/// The policy from NCHW `[batch, pc, hw]` to the evaluator's NHWC `[batch, hw, pc]`.
pub(crate) fn policy_to_nhwc(nchw: &[f32], batch: usize, pc: usize, hw: usize) -> Vec<f32> {
    let mut out = vec![0.0; batch * hw * pc];
    for b in 0..batch {
        for ch in 0..pc {
            for pos in 0..hw {
                out[(b * hw + pos) * pc + ch] = nchw[(b * pc + ch) * hw + pos];
            }
        }
    }
    out
}

/// KataGo's MPSGraph net on a non-Apple system: never there.
#[cfg(not(target_vendor = "apple"))]
pub(crate) struct MpsGraph(std::convert::Infallible);

#[cfg(not(target_vendor = "apple"))]
impl MpsGraph {
    /// # Errors
    ///
    /// Always: Metal is only on Apple's systems.
    pub(crate) fn new(desc: &ModelDesc, nn_x: usize, nn_y: usize) -> Result<Self, String> {
        let _ = (desc, nn_x, nn_y);
        Err("Metal is only on Apple's systems".to_owned())
    }
}

#[cfg(not(target_vendor = "apple"))]
impl Backend for MpsGraph {
    fn name(&self) -> &'static str {
        match self.0 {}
    }

    fn batch_policy(&self) -> BatchPolicy {
        match self.0 {}
    }

    fn apply(&self, _: &NetInput<'_>) -> Result<NetOutput, BackendError> {
        match self.0 {}
    }
}
