//! KataGo's own Metal backend, its MPSGraph path (`metallayers.swift` and the MPSGraph part
//! of `metalbackend.swift`, KataGo 1.19.0), in Rust: the net as one MPSGraph, whose trunk runs in
//! f16 or f32 and in NCHW, but for its transformer blocks (`tokens`).
//! The Core ML (Neural Engine) path is not ported (DIFFERENCES.md).
//!
//! The graph is built through [`Ops`], so the same building code makes an MPSGraph on Apple's
//! systems (`device`) and computes the graph on the CPU in the tests (`cpu`), where there is
//! no Apple GPU.

#[cfg(test)]
mod cpu;
#[cfg(target_vendor = "apple")]
mod device;
#[cfg(any(target_vendor = "apple", test))]
mod limits;
mod pad;
#[cfg(test)]
mod tests;
mod tokens;

#[cfg(target_vendor = "apple")]
pub(crate) use device::MpsGraph;
pub(crate) use pad::PadBatch;

#[cfg(not(target_vendor = "apple"))]
use std::sync::Arc;

#[cfg(not(target_vendor = "apple"))]
use crate::nn::backend::{
    BackendError, BatchPolicy, ComputeContext, ComputeHandle, HandleParams, ModelHeader,
};

use crate::nn::desc::{
    Activation, ActivationLayerDesc, BatchNormLayerDesc, Block, ConvLayerDesc,
    GlobalPoolingResidualBlockDesc, MatBiasLayerDesc, MatMulLayerDesc, ModelDesc,
    NestedBottleneckResidualBlockDesc, ResidualBlockDesc, RmsNormLayerDesc, SgfMetadataEncoderDesc,
    TrunkTip,
};

/// The type of a tensor's values. `MPSDataType`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum Float {
    F32,
    F16,
}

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
/// `input`) or the size left over (in `reshape`). The tensors one operation takes are of the same
/// type, which its result has too, but that of `less`, which only `select` takes.
pub(crate) trait Ops {
    /// A tensor of the graph.
    type T: Clone;
    /// `placeholder`, in f32.
    fn input(&mut self, which: Input, shape: &[isize]) -> Self::T;
    /// The type of `x`'s values.
    fn float(&self, x: &Self::T) -> Float;
    /// `cast`.
    fn cast(&mut self, x: &Self::T, to: Float) -> Self::T;
    /// `MPSGraph.floatConstant`: `data` converted to `float`.
    fn constant(&mut self, data: &[f32], shape: &[usize], float: Float) -> Self::T;
    /// `constant(scalar)`.
    fn scalar(&mut self, value: f64, float: Float) -> Self::T;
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
    /// `split(splitSizes)`: `x` cut along `axis` into parts of `sizes`.
    fn split(&mut self, x: &Self::T, sizes: &[usize], axis: usize) -> Vec<Self::T>;
    /// `reverse`, along one axis.
    fn reverse(&mut self, x: &Self::T, axis: usize) -> Self::T;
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
    /// In the type of the part of the net being built: that of the trunk, then f32 in the heads.
    mask: O::T,
    /// In f32, as the other values computed from the mask.
    mask_sum: O::T,
    mask_sum_sqrt_s14_m01: O::T,
    /// Every board fills the net (`requireMaxBoardSize`), so the mask is all ones and what it
    /// only multiplies by, lowers or biases is left out. `optimizeIdentityMask`.
    exact: bool,
}

/// Converts a channel count from the model file.
fn n(c: i32) -> usize {
    usize::try_from(c).unwrap_or(0)
}

/// Converts a size to a shape's entry.
fn s(c: usize) -> isize {
    isize::try_from(c).unwrap_or(isize::MAX)
}

/// Builds the whole net for `nn_x × nn_y` boards. `MPSGraphModelHandle.init`, with
/// `optimizeIdentityMask` if `exact`: every board then fills the net, the values computed from
/// the mask are constants, and the batch norms, the pooling's maximum and the transformer blocks
/// leave the mask out.
///
/// With `float` f16, the trunk runs in f16, but for the sums in its global pooling and RMSNorm,
/// and Mish, which run in f32. The heads stay in f32: they cost little, and the search uses their
/// outputs. As KataGo's Metal backend, this does not apply scale 8.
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
    float: Float,
    exact: bool,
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
    let (mask_sum, mask_sum_sqrt_s14_m01, mask_sum_sqrt_s14_m01_square_s01) = if exact {
        mask_sums_of_a_full_board(o, nn_x * nn_y)
    } else {
        mask_sums(o, &mask)
    };
    let input = cast_if_needed(o, &input, float);
    let global = cast_if_needed(o, &global, float);
    let meta = meta.map(|m| cast_if_needed(o, &m, float));
    let trunk_mask = cast_if_needed(o, &mask, float);
    let mut b = Builder {
        o,
        nn_x,
        nn_y,
        mask: trunk_mask,
        mask_sum,
        mask_sum_sqrt_s14_m01,
        exact,
    };
    let trunk = b.trunk(desc, &input, &global, meta.as_ref())?;
    let trunk = cast_if_needed(b.o, &trunk, Float::F32);
    b.mask = mask;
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

/// `MaskSumLayer`, `MaskSumSqrtS14M01Layer` and `MaskSumSqrtS14M01SquareS01Layer` from the
/// mask: the board's area, `(sqrt(area) - 14) × 0.1`, and its square less 0.1, in f32.
fn mask_sums<O: Ops>(o: &mut O, mask: &O::T) -> (O::T, O::T, O::T) {
    let mask_sum = o.reduce(Reduce::Sum, mask, &[2, 3]);
    let sqrt = o.unary(Unary::Sqrt, &mask_sum);
    let fourteen = o.scalar(14.0, Float::F32);
    let tenth = o.scalar(0.1, Float::F32);
    let sub = o.binary(Binary::Sub, &sqrt, &fourteen);
    let sqrt_s14_m01 = o.binary(Binary::Mul, &sub, &tenth);
    let sq = o.unary(Unary::Square, &sqrt_s14_m01);
    let square_s01 = o.binary(Binary::Sub, &sq, &tenth);
    (mask_sum, sqrt_s14_m01, square_s01)
}

/// The same three as constants, for boards that all fill a net of `area` points: the layers'
/// initializers for `optimizeIdentityMask`, which compute them in double precision.
fn mask_sums_of_a_full_board<O: Ops>(o: &mut O, area: usize) -> (O::T, O::T, O::T) {
    #[expect(clippy::cast_precision_loss, reason = "a board's area, at most 361")]
    let area = area as f64;
    let sqrt_s14_m01 = (area.sqrt() - 14.0) * 0.1;
    let square_s01 = sqrt_s14_m01 * sqrt_s14_m01 - 0.1;
    (
        o.scalar(area, Float::F32),
        o.scalar(sqrt_s14_m01, Float::F32),
        o.scalar(square_s01, Float::F32),
    )
}

/// `x` in `to`. `MPSGraph.castIfNeeded`.
fn cast_if_needed<O: Ops>(o: &mut O, x: &O::T, to: Float) -> O::T {
    if o.float(x) == to {
        x.clone()
    } else {
        o.cast(x, to)
    }
}

/// Refuses a dilated convolution, which KataGo's MPSGraph layer would compute without the
/// dilation. `metalbackend.cpp` `convLayerDescToSwift`.
fn check_dilation(d: &ConvLayerDesc) -> Result<(), String> {
    if d.dilation_x != 1 || d.dilation_y != 1 {
        return Err(format!(
            "{}: a dilated convolution is not supported by the Metal backend",
            d.name
        ));
    }
    Ok(())
}

/// Refuses what `metalbackend.cpp` `activationLayerDescToSwift` refuses: Mish scale 8.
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
        check_dilation(d)?;
        let float = self.o.float(x);
        let w = self.o.constant(
            &d.weights,
            &[
                n(d.out_channels),
                n(d.in_channels),
                n(d.conv_y_size),
                n(d.conv_x_size),
            ],
            float,
        );
        Ok(self.o.conv2d(x, &w))
    }

    /// `BatchNormLayer`: the merged scale and bias, then the mask.
    fn bn(&mut self, x: &O::T, d: &BatchNormLayerDesc) -> O::T {
        let shape = [1, n(d.num_channels), 1, 1];
        let float = self.o.float(x);
        let scale = self.o.constant(&d.merged_scale, &shape, float);
        let bias = self.o.constant(&d.merged_bias, &shape, float);
        let scaled = self.o.binary(Binary::Mul, x, &scale);
        let normalized = self.o.binary(Binary::Add, &scaled, &bias);
        if self.exact {
            return normalized;
        }
        self.o.binary(Binary::Mul, &normalized, &self.mask)
    }

    /// `ActivationLayer`, with `MPSGraph.silu`.
    fn act(&mut self, x: &O::T, a: Activation) -> O::T {
        match a {
            Activation::Relu => self.o.unary(Unary::Relu, x),
            Activation::Mish | Activation::MishScale8 => self.mish(x),
            Activation::Silu => {
                let sig = self.o.unary(Unary::Sigmoid, x);
                self.o.binary(Binary::Mul, x, &sig)
            }
            Activation::Identity => x.clone(),
        }
    }

    /// `MPSGraph.mish`: `x * tanh(softplus(x))`, always in f32, since `log(1 + exp(x))` loses most
    /// of its precision for negative `x` in f16.
    fn mish(&mut self, x: &O::T) -> O::T {
        /// Above it, `softplus(x)` is `x` to within f32's rounding.
        const THRESHOLD: f64 = 20.0;
        let o = &mut *self.o;
        let float = o.float(x);
        let x = cast_if_needed(o, x, Float::F32);
        let threshold = o.scalar(THRESHOLD, Float::F32);
        let min = o.binary(Binary::Min, &x, &threshold);
        let exp = o.unary(Unary::Exp, &min);
        let one = o.scalar(1.0, Float::F32);
        let add = o.binary(Binary::Add, &exp, &one);
        let log = o.unary(Unary::Log, &add);
        let less = o.less(&x, &threshold);
        let softplus = o.select(&less, &log, &x);
        let tanh = o.unary(Unary::Tanh, &softplus);
        let y = o.binary(Binary::Mul, &x, &tanh);
        cast_if_needed(o, &y, float)
    }

    /// `BatchNormLayer` then `ActivationLayer`.
    fn bn_act(&mut self, x: &O::T, bn: &BatchNormLayerDesc, a: &ActivationLayerDesc) -> O::T {
        let y = self.bn(x, bn);
        self.act(&y, a.activation)
    }

    /// `MatMulLayer`: `x` as `[-1, in]` times the `[in, out]` weights.
    fn matmul(&mut self, x: &O::T, d: &MatMulLayerDesc) -> O::T {
        let float = self.o.float(x);
        let shape = [n(d.in_channels), n(d.out_channels)];
        let w = self.o.constant(&d.weights, &shape, float);
        let x = self.o.reshape(x, &[-1, s(n(d.in_channels))]);
        self.o.matmul(&x, &w)
    }

    /// `MatBiasLayer`.
    fn mat_bias(&mut self, x: &O::T, d: &MatBiasLayerDesc) -> O::T {
        let float = self.o.float(x);
        let w = self.o.constant(&d.weights, &[1, n(d.num_channels)], float);
        self.o.binary(Binary::Add, x, &w)
    }

    /// `AddNCBiasLayer`: a `[batch, c]` bias added at every position.
    fn add_nc_bias(&mut self, x: &O::T, bias: &O::T, c: usize) -> O::T {
        let bias = self.o.reshape(bias, &[-1, s(c), 1, 1]);
        self.o.binary(Binary::Add, x, &bias)
    }

    /// The mean over the board and the mean scaled by the board's size, the first two
    /// channel groups of both pooling layers, for `x` in f32.
    fn means(&mut self, x: &O::T) -> (O::T, O::T) {
        let sum = self.o.reduce(Reduce::Sum, x, &[2, 3]);
        let mean = self.o.binary(Binary::Div, &sum, &self.mask_sum);
        let mean_mask = self
            .o
            .binary(Binary::Mul, &mean, &self.mask_sum_sqrt_s14_m01);
        (mean, mean_mask)
    }

    /// `GlobalPoolingLayer`: mean, scaled mean, and the max over the board (positions off
    /// the board lowered by 1). Pools in f32, since a sum over the board can lose precision or
    /// overflow in f16.
    fn gpool(&mut self, x: &O::T) -> O::T {
        let float = self.o.float(x);
        let x = cast_if_needed(self.o, x, Float::F32);
        let (mean, mean_mask) = self.means(&x);
        let max = if self.exact {
            self.o.reduce(Reduce::Max, &x, &[2, 3])
        } else {
            let one = self.o.scalar(1.0, Float::F32);
            let mask = cast_if_needed(self.o, &self.mask, Float::F32);
            let mask_m1 = self.o.binary(Binary::Sub, &mask, &one);
            let added = self.o.binary(Binary::Add, &x, &mask_m1);
            self.o.reduce(Reduce::Max, &added, &[2, 3])
        };
        let pooled = self.o.concat(&[mean, mean_mask, max], 1);
        cast_if_needed(self.o, &pooled, float)
    }

    /// `GlobalPoolingValueLayer`, in the value head, which is in f32.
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

    /// `BlockStack`: each run of blocks that can be computed by rows of tokens (`tokens`)
    /// changes layout only at its ends.
    fn blocks(&mut self, x: &O::T, blocks: &[Block]) -> Result<O::T, String> {
        let mut x = x.clone();
        let mut token_mask = None;
        let mut i = 0;
        while i < blocks.len() {
            let run = blocks[i..]
                .iter()
                .take_while(|b| tokens::supports(b))
                .count();
            if run > 0 {
                let mask = match token_mask.take() {
                    Some(m) => m,
                    None => self.token_mask(),
                };
                x = self.token_run(&x, &blocks[i..i + run], &mask)?;
                token_mask = Some(mask);
                i += run;
                continue;
            }
            x = match &blocks[i] {
                Block::Ordinary(d) => self.residual(&x, d)?,
                Block::GlobalPooling(d) => self.gpool_block(&x, d)?,
                Block::NestedBottleneck(d) => self.nested(&x, d)?,
                Block::TransformerAttention(_) | Block::TransformerFfn(_) => {
                    unreachable!("tokens::supports every transformer block")
                }
            };
            i += 1;
        }
        Ok(x)
    }

    /// `TrunkRMSNormLayer`, the trunk tip's RMSNorm with its activation. The sum of squares is in
    /// f32, since it can overflow f16, and so is the division by its root: a position off the
    /// board, whose sum is 0, could overflow to infinity there, and the mask would make it NaN.
    fn trunk_rms_norm(&mut self, x: &O::T, d: &RmsNormLayerDesc, a: Activation) -> O::T {
        let c = n(d.num_channels);
        let o = &mut *self.o;
        let float = o.float(x);
        let mask = cast_if_needed(o, &self.mask, Float::F32);
        let x = cast_if_needed(o, x, Float::F32);
        let masked = o.binary(Binary::Mul, &x, &mask);
        let sq = o.unary(Unary::Square, &masked);
        let mean_sq = if d.spatial {
            let sum_sq = o.reduce(Reduce::Sum, &sq, &[1, 2, 3]);
            let count = o.reduce(Reduce::Sum, &mask, &[1, 2, 3]);
            let c = o.scalar(c as f64, Float::F32);
            let total = o.binary(Binary::Mul, &count, &c);
            o.binary(Binary::Div, &sum_sq, &total)
        } else {
            let sum_sq = o.reduce(Reduce::Sum, &sq, &[1]);
            let inv_c = o.scalar(1.0 / c as f64, Float::F32);
            o.binary(Binary::Mul, &sum_sq, &inv_c)
        };
        let eps = o.scalar(f64::from(d.epsilon), Float::F32);
        let plus = o.binary(Binary::Add, &mean_sq, &eps);
        let denom = o.unary(Unary::Sqrt, &plus);
        let normalized = o.binary(Binary::Div, &masked, &denom);
        let normalized = cast_if_needed(o, &normalized, float);
        let gamma = o.constant(&d.gamma, &[1, c, 1, 1], float);
        let beta = o.constant(&d.beta, &[1, c, 1, 1], float);
        let scaled = o.binary(Binary::Mul, &normalized, &gamma);
        let shifted = o.binary(Binary::Add, &scaled, &beta);
        let activated = self.act(&shifted, a);
        self.o.binary(Binary::Mul, &activated, &self.mask)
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

/// Refuses a board that does not fill the net, which a net without the mask's work would
/// compute wrongly without a sign. KataGo checks the first batch
/// (`MetalProcess::getMetalOutput`, `maskIdentityChecked`); here every batch, so that a later
/// smaller board is refused too.
pub(crate) fn check_full_boards(mask: &[f32]) -> Result<(), crate::nn::backend::BackendError> {
    if mask.iter().all(|&m| m == 1.0) {
        Ok(())
    } else {
        Err(crate::nn::backend::BackendError(
            "requireMaxBoardSize = true, but a board does not fill the net".to_owned(),
        ))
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
    pub(crate) fn new(
        desc: &ModelDesc,
        nn_x: usize,
        nn_y: usize,
        pad: PadBatch,
        float: (Float, bool),
    ) -> Result<Self, String> {
        let _ = (desc, nn_x, nn_y, pad, float);
        Err("Metal is only on Apple's systems".to_owned())
    }
}

#[cfg(not(target_vendor = "apple"))]
impl ComputeContext for MpsGraph {
    fn name(&self) -> &'static str {
        match self.0 {}
    }

    fn batch_policy(&self) -> BatchPolicy {
        match self.0 {}
    }

    fn model_header(&self) -> &ModelHeader {
        match self.0 {}
    }

    fn create_handle(
        self: Arc<Self>,
        _: &HandleParams,
    ) -> Result<Box<dyn ComputeHandle>, BackendError> {
        match self.0 {}
    }
}
