//! One forward pass of the net on the CPU, in 32-bit floats.
//!
//! Follows KataGo 1.19.0 `cpp/neuralnet/eigenbackend.cpp`: the same layers in the same order,
//! with every tensor laid out NHWC (`[batch][y][x][channel]`), which is the memory order of
//! KataGo's column-major `(channel, x, y, batch)` tensors. The arithmetic is in
//! [`super::cpu_kernels`].

use std::cell::RefCell;
use std::collections::HashMap;
use std::sync::Arc;

use super::desc::{
    Activation, ActivationLayerDesc, BatchNormLayerDesc, Block, ConvLayerDesc, MatBiasLayerDesc,
    MatMulLayerDesc, ModelDesc, ModelError, PolicyHeadDesc, SgfMetadataEncoderDesc, TrunkDesc,
    TrunkTip, ValueHeadDesc,
};

use super::backend::{
    self, BackendError, BatchPolicy, ContextParams, HandleParams, LoadedModel, ModelHeader,
    NetInput, NetOutput, SharedHandle,
};

use super::aligned::AlignedBuf;
use super::cpu_kernels::{self, Act, Isa, Output};
use super::packed::PackedMatrices;
pub use super::packed::WeightPrecision;

/// Runs `$body` with `$A` the kernel of `$activation`, chosen once for a whole layer.
macro_rules! with_activation {
    ($activation:expr, |$A:ident| $body:expr) => {
        match $activation {
            Activation::Identity => {
                type $A = cpu_kernels::Identity;
                $body
            }
            Activation::Relu => {
                type $A = cpu_kernels::Relu;
                $body
            }
            Activation::Mish => {
                type $A = cpu_kernels::Mish;
                $body
            }
            Activation::Silu => {
                type $A = cpu_kernels::Silu;
                $body
            }
            Activation::MishScale8 => {
                type $A = cpu_kernels::MishScale8;
                $body
            }
        }
    };
}

#[path = "conv.rs"]
mod conv;
#[path = "transformer.rs"]
pub(crate) mod transformer;

use conv::ConvLayer;
use transformer::{AttentionBlock, FfnBlock, RmsNorm};

thread_local! {
    /// The scratch buffers of the thread that runs the net, by length. KataGo
    /// `SimpleAllocator` in `ScratchBuffers`, one per `ComputeHandle`; here one per thread,
    /// since the evaluations run on the threads that ask for them.
    static SCRATCH: RefCell<HashMap<usize, Vec<AlignedBuf>>> = RefCell::new(HashMap::new());
}

/// A scratch buffer taken from this thread's [`SCRATCH`] and put back when dropped. KataGo
/// `SizedBuf` (`cpp/core/simpleallocator.h`): reused buffers keep their old contents, so
/// whoever takes one writes all of it.
struct SizedBuf {
    buf: AlignedBuf,
}

impl SizedBuf {
    /// KataGo `SizedBuf::SizedBuf`.
    fn new(size: usize) -> Self {
        let buf = SCRATCH
            .with(|s| s.borrow_mut().get_mut(&size).and_then(Vec::pop))
            .unwrap_or_else(|| AlignedBuf::zeroed(size));
        Self { buf }
    }
}

impl Drop for SizedBuf {
    /// KataGo `SizedBuf::~SizedBuf`.
    fn drop(&mut self) {
        let buf = std::mem::take(&mut self.buf);
        // At thread exit the pool may be gone already; the buffer is then just freed.
        let _ = SCRATCH.try_with(|s| s.borrow_mut().entry(buf.len()).or_default().push(buf));
    }
}

impl std::ops::Deref for SizedBuf {
    type Target = [f32];
    fn deref(&self) -> &[f32] {
        &self.buf
    }
}

impl std::ops::DerefMut for SizedBuf {
    fn deref_mut(&mut self) -> &mut [f32] {
        &mut self.buf
    }
}

/// The board size the net runs at and the batch size.
#[derive(Debug, Clone, Copy)]
struct Dims {
    batch: usize,
    x_len: usize,
    y_len: usize,
}

impl Dims {
    fn area(self) -> usize {
        self.x_len * self.y_len
    }
    fn rows(self) -> usize {
        self.batch * self.area()
    }
}

/// The board mask, channel 0 of the spatial input, and its sum per batch row.
struct Mask {
    mask: Vec<f32>,
    sum: Vec<f32>,
}

/// How the CPU net holds its weights and computes its convolutions.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct LayerOptions {
    /// The precision the weights are held in.
    pub(crate) precision: WeightPrecision,
    /// Computes 3×3 and 5×5 convolutions with KataGo's Winograd tiles (faster, the 3×3
    /// weights four times the size), or else with image patches (`eigenUseWinograd`,
    /// DIFFERENCES.md).
    pub(crate) winograd: bool,
}

/// A batch norm with its activation, zero off the board. KataGo `BatchNormLayer`.
struct BatchNormLayer {
    scale: Vec<f32>,
    bias: Vec<f32>,
    activation: Activation,
}

impl BatchNormLayer {
    fn new(desc: &BatchNormLayerDesc, act: &ActivationLayerDesc) -> Self {
        Self {
            scale: desc.merged_scale.clone(),
            bias: desc.merged_bias.clone(),
            activation: act.activation,
        }
    }

    fn apply(&self, mask: &Mask, input: &[f32], output: &mut [f32]) {
        with_activation!(self.activation, |A| self
            .apply_rows::<A>(mask, input, output));
    }

    /// KataGo `BatchNormLayer::applyRows`.
    fn apply_rows<A: Act>(&self, mask: &Mask, input: &[f32], output: &mut [f32]) {
        let isa = Isa::detect();
        let c = self.scale.len();
        let rows = output.chunks_exact_mut(c).zip(input.chunks_exact(c));
        for ((row_out, row_in), &m) in rows.zip(&mask.mask) {
            if m == 1.0 {
                cpu_kernels::norm_row::<A>(isa, row_in, &self.scale, &self.bias, row_out);
            } else {
                row_out.fill(0.0);
            }
        }
    }
}

/// KataGo `MatMulLayer`: `out[n] = in[n] × weights`.
struct MatMulLayer {
    out_channels: usize,
    weights: PackedMatrices,
}

impl MatMulLayer {
    #[cfg(test)]
    fn new(desc: &MatMulLayerDesc) -> Self {
        Self::with(desc, WeightPrecision::F32)
    }

    fn with(desc: &MatMulLayerDesc, p: WeightPrecision) -> Self {
        Self::reordered(desc, p, |oc| oc)
    }

    /// With the output channels in another order: channel `oc` is the one that would have
    /// been channel `original(oc)`.
    fn reordered(
        desc: &MatMulLayerDesc,
        p: WeightPrecision,
        original: impl Fn(usize) -> usize,
    ) -> Self {
        let (ics, ocs) = (desc.in_channels as usize, desc.out_channels as usize);
        Self {
            out_channels: ocs,
            weights: PackedMatrices::new((1, ics, ocs), p, |_, ic, oc| {
                desc.weights[ic * ocs + original(oc)]
            }),
        }
    }

    fn apply(&self, batch: usize, input: &[f32]) -> SizedBuf {
        let mut out = SizedBuf::new(batch * self.out_channels);
        self.weights
            .apply(0, batch, input, &mut out, Output::Replace);
        out
    }
}

/// KataGo `MatBiasLayer`.
fn add_bias(desc: &MatBiasLayerDesc, values: &mut [f32]) {
    for row in values.chunks_exact_mut(desc.weights.len()) {
        row.iter_mut().zip(&desc.weights).for_each(|(v, b)| *v += b);
    }
}

/// KataGo `ActivationLayer`.
fn activate_all(act: &ActivationLayerDesc, values: &mut [f32]) {
    let isa = Isa::detect();
    with_activation!(act.activation, |A| cpu_kernels::activate::<A>(isa, values));
}

/// Adds one bias per batch row and channel to every position. KataGo `addNCBiasInplace`.
fn add_nc_bias(d: Dims, values: &mut [f32], bias: &[f32]) {
    let c = bias.len() / d.batch;
    for (n, rows) in values.chunks_exact_mut(d.area() * c).enumerate() {
        let b = &bias[n * c..(n + 1) * c];
        for row in rows.chunks_exact_mut(c) {
            row.iter_mut().zip(b).for_each(|(v, b)| *v += b);
        }
    }
}

/// Mean, scaled mean and max over the board of each channel. KataGo `poolRowsGPool`.
fn pool_rows_gpool(d: Dims, mask: &Mask, input: &[f32]) -> Vec<f32> {
    let isa = Isa::detect();
    let c = input.len() / d.rows();
    let mut out = vec![0.0; d.batch * c * 3];
    for (n, o) in out.chunks_exact_mut(3 * c).enumerate() {
        let (sum, rest) = o.split_at_mut(c);
        let (scaled, max) = rest.split_at_mut(c);
        max.fill(-1.0);
        let rows = input[n * d.area() * c..].chunks_exact(c);
        for (row, &m) in rows.zip(&mask.mask[n * d.area()..][..d.area()]) {
            // Off the board the input is 0, so x + mask - 1 is -1 there, below any activation.
            cpu_kernels::pool_row(isa, row, m - 1.0, sum, max);
        }
        let div = mask.sum[n];
        for (s, scaled) in sum.iter_mut().zip(scaled) {
            *s /= div;
            *scaled = *s * (div.sqrt() - 14.0) * 0.1;
        }
    }
    out
}

/// Mean and two scaled means of each channel. KataGo `poolRowsValueHead`.
fn pool_rows_value_head(d: Dims, mask: &Mask, input: &[f32]) -> Vec<f32> {
    let c = input.len() / d.rows();
    let mut out = vec![0.0; d.batch * c * 3];
    for (n, o) in out.chunks_exact_mut(3 * c).enumerate() {
        let (sum, rest) = o.split_at_mut(c);
        let (scaled1, scaled2) = rest.split_at_mut(c);
        for row in input[n * d.area() * c..].chunks_exact(c).take(d.area()) {
            sum.iter_mut().zip(row).for_each(|(s, x)| *s += x);
        }
        let div = mask.sum[n];
        let sqrt_div = div.sqrt();
        for ((s, scaled1), scaled2) in sum.iter_mut().zip(scaled1).zip(scaled2) {
            *s /= div;
            *scaled1 = *s * (sqrt_div - 14.0) * 0.1;
            *scaled2 = *s * ((sqrt_div - 14.0) * (sqrt_div - 14.0) * 0.01 - 0.1);
        }
    }
    out
}

/// A batch norm and activation followed by a convolution. KataGo `NormActConv`.
struct NormActConv {
    norm: BatchNormLayer,
    conv: ConvLayer,
}

impl NormActConv {
    fn new(
        bn: &BatchNormLayerDesc,
        act: &ActivationLayerDesc,
        conv: &ConvLayerDesc,
        p: LayerOptions,
    ) -> Result<Self, ModelError> {
        Ok(Self {
            norm: BatchNormLayer::new(bn, act),
            conv: ConvLayer::with(conv, p)?,
        })
    }

    /// Applies the norm to `input` and the convolution to the result, into `output`.
    fn apply(&self, d: Dims, mask: &Mask, input: &[f32], output: &mut [f32], output_mode: Output) {
        let mut normed = SizedBuf::new(input.len());
        self.norm.apply(mask, input, &mut normed);
        self.conv.apply(d, &normed, output, output_mode);
    }
}

/// KataGo `GlobalPoolingResidualBlock`.
struct GlobalPoolingBlock {
    pre_bn: BatchNormLayer,
    regular_conv: ConvLayer,
    gpool_conv: ConvLayer,
    gpool_bn: BatchNormLayer,
    gpool_to_bias_mul: MatMulLayer,
    norm_act_conv2: NormActConv,
}

/// A block of the trunk, ready to run. KataGo `ResidualBlockIntf` and its kinds.
enum ResidualBlock {
    Ordinary(NormActConv, NormActConv),
    GlobalPooling(Box<GlobalPoolingBlock>),
    NestedBottleneck(NormActConv, Vec<ResidualBlock>, NormActConv),
    TransformerAttention(Box<AttentionBlock>),
    TransformerFfn(Box<FfnBlock>),
}

impl ResidualBlock {
    fn new(block: &Block, p: LayerOptions) -> Result<Self, ModelError> {
        Ok(match block {
            Block::Ordinary(b) => Self::Ordinary(
                NormActConv::new(&b.pre_bn, &b.pre_activation, &b.regular_conv, p)?,
                NormActConv::new(&b.mid_bn, &b.mid_activation, &b.final_conv, p)?,
            ),
            Block::GlobalPooling(b) => Self::GlobalPooling(Box::new(GlobalPoolingBlock {
                pre_bn: BatchNormLayer::new(&b.pre_bn, &b.pre_activation),
                regular_conv: ConvLayer::with(&b.regular_conv, p)?,
                gpool_conv: ConvLayer::with(&b.gpool_conv, p)?,
                gpool_bn: BatchNormLayer::new(&b.gpool_bn, &b.gpool_activation),
                gpool_to_bias_mul: MatMulLayer::with(&b.gpool_to_bias_mul, p.precision),
                norm_act_conv2: NormActConv::new(&b.mid_bn, &b.mid_activation, &b.final_conv, p)?,
            })),
            Block::NestedBottleneck(b) => Self::NestedBottleneck(
                NormActConv::new(&b.pre_bn, &b.pre_activation, &b.pre_conv, p)?,
                b.blocks
                    .iter()
                    .map(|b| Self::new(b, p))
                    .collect::<Result<_, _>>()?,
                NormActConv::new(&b.post_bn, &b.post_activation, &b.post_conv, p)?,
            ),
            Block::TransformerAttention(b) => {
                Self::TransformerAttention(Box::new(AttentionBlock::new(b, p.precision)))
            }
            Block::TransformerFfn(b) => {
                Self::TransformerFfn(Box::new(FfnBlock::new(b, p.precision)?))
            }
        })
    }

    /// Adds the block's output to `trunk`.
    fn apply(&self, d: Dims, mask: &Mask, trunk: &mut [f32]) {
        match self {
            Self::Ordinary(first, second) => {
                let mut mid = SizedBuf::new(d.rows() * first.conv.out_channels);
                first.apply(d, mask, trunk, &mut mid, Output::Replace);
                second.apply(d, mask, &mid, trunk, Output::Add);
            }
            Self::GlobalPooling(b) => {
                let mut normed = SizedBuf::new(trunk.len());
                b.pre_bn.apply(mask, trunk, &mut normed);
                let mut regular = SizedBuf::new(d.rows() * b.regular_conv.out_channels);
                b.regular_conv
                    .apply(d, &normed, &mut regular, Output::Replace);
                let mut gpool = SizedBuf::new(d.rows() * b.gpool_conv.out_channels);
                b.gpool_conv.apply(d, &normed, &mut gpool, Output::Replace);
                let mut gpool2 = SizedBuf::new(gpool.len());
                b.gpool_bn.apply(mask, &gpool, &mut gpool2);
                let pooled = pool_rows_gpool(d, mask, &gpool2);
                let bias = b.gpool_to_bias_mul.apply(d.batch, &pooled);
                add_nc_bias(d, &mut regular, &bias);
                b.norm_act_conv2
                    .apply(d, mask, &regular, trunk, Output::Add);
            }
            Self::NestedBottleneck(first, blocks, last) => {
                let mut mid = SizedBuf::new(d.rows() * first.conv.out_channels);
                first.apply(d, mask, trunk, &mut mid, Output::Replace);
                blocks
                    .iter()
                    .for_each(|block| block.apply(d, mask, &mut mid));
                last.apply(d, mask, &mid, trunk, Output::Add);
            }
            Self::TransformerAttention(b) => b.apply(d, mask, trunk),
            Self::TransformerFfn(b) => b.apply(d, mask, trunk),
        }
    }
}

/// KataGo `SGFMetadataEncoder`.
struct MetadataEncoder {
    desc: SgfMetadataEncoderDesc,
    mul1: MatMulLayer,
    mul2: MatMulLayer,
    mul3: MatMulLayer,
}

impl MetadataEncoder {
    fn apply(&self, batch: usize, input: &[f32]) -> SizedBuf {
        let mut x = self.mul1.apply(batch, input);
        add_bias(&self.desc.bias1, &mut x);
        activate_all(&self.desc.act1, &mut x);
        let mut x = self.mul2.apply(batch, &x);
        add_bias(&self.desc.bias2, &mut x);
        activate_all(&self.desc.act2, &mut x);
        self.mul3.apply(batch, &x)
    }
}

/// KataGo `Trunk`.
struct Trunk {
    initial_conv: ConvLayer,
    initial_mat_mul: MatMulLayer,
    metadata_encoder: Option<MetadataEncoder>,
    blocks: Vec<ResidualBlock>,
    tip: Tip,
}

/// The norm at the trunk's tip, with its activation.
enum Tip {
    BatchNorm(BatchNormLayer),
    RmsNorm(RmsNorm),
}

impl Trunk {
    fn new(desc: &TrunkDesc, p: LayerOptions) -> Result<Self, ModelError> {
        Ok(Self {
            initial_conv: ConvLayer::with(&desc.initial_conv, p)?,
            initial_mat_mul: MatMulLayer::with(&desc.initial_mat_mul, p.precision),
            metadata_encoder: desc.sgf_metadata_encoder.as_ref().map(|e| MetadataEncoder {
                desc: e.clone(),
                mul1: MatMulLayer::with(&e.mul1, p.precision),
                mul2: MatMulLayer::with(&e.mul2, p.precision),
                mul3: MatMulLayer::with(&e.mul3, p.precision),
            }),
            blocks: desc
                .blocks
                .iter()
                .map(|b| ResidualBlock::new(b, p))
                .collect::<Result<_, _>>()?,
            tip: match &desc.trunk_tip {
                TrunkTip::BatchNorm(bn) => {
                    Tip::BatchNorm(BatchNormLayer::new(bn, &desc.trunk_tip_activation))
                }
                TrunkTip::RmsNorm(norm) => {
                    Tip::RmsNorm(RmsNorm::new(norm, desc.trunk_tip_activation.activation))
                }
            },
        })
    }

    fn apply(&self, d: Dims, mask: &Mask, input: &NetInput<'_>) -> Vec<f32> {
        let c = self.initial_conv.out_channels;
        let mut trunk = vec![0.0; d.rows() * c];
        self.initial_conv
            .apply(d, input.spatial, &mut trunk, Output::Replace);
        let global_bias = self.initial_mat_mul.apply(d.batch, input.global);
        add_nc_bias(d, &mut trunk, &global_bias);
        if let (Some(encoder), Some(meta)) = (&self.metadata_encoder, input.meta) {
            add_nc_bias(d, &mut trunk, &encoder.apply(d.batch, meta));
        }
        self.blocks
            .iter()
            .for_each(|block| block.apply(d, mask, &mut trunk));
        let mut out = vec![0.0; trunk.len()];
        match &self.tip {
            Tip::BatchNorm(bn) => bn.apply(mask, &trunk, &mut out),
            Tip::RmsNorm(norm) => norm.apply(d, mask, &trunk, &mut out),
        }
        out
    }
}

/// KataGo `PolicyHead`.
struct PolicyHead {
    desc: PolicyHeadDesc,
    p1_conv: ConvLayer,
    g1_conv: ConvLayer,
    g1_bn: BatchNormLayer,
    gpool_to_bias_mul: MatMulLayer,
    p1_bn: BatchNormLayer,
    p2_conv: ConvLayer,
    gpool_to_pass_mul: MatMulLayer,
    gpool_to_pass_mul2: Option<MatMulLayer>,
}

impl PolicyHead {
    fn new(desc: &PolicyHeadDesc, p: LayerOptions) -> Result<Self, ModelError> {
        Ok(Self {
            desc: desc.clone(),
            p1_conv: ConvLayer::with(&desc.p1_conv, p)?,
            g1_conv: ConvLayer::with(&desc.g1_conv, p)?,
            g1_bn: BatchNormLayer::new(&desc.g1_bn, &desc.g1_activation),
            gpool_to_bias_mul: MatMulLayer::with(&desc.gpool_to_bias_mul, p.precision),
            p1_bn: BatchNormLayer::new(&desc.p1_bn, &desc.p1_activation),
            p2_conv: ConvLayer::with(&desc.p2_conv, p)?,
            gpool_to_pass_mul: MatMulLayer::with(&desc.gpool_to_pass_mul, p.precision),
            gpool_to_pass_mul2: desc
                .gpool_to_pass_mul2
                .as_ref()
                .map(|m| MatMulLayer::with(m, p.precision)),
        })
    }

    /// The spatial policy logits and the pass logits.
    fn apply(&self, d: Dims, mask: &Mask, trunk: &[f32]) -> (Vec<f32>, Vec<f32>) {
        let mut p1 = SizedBuf::new(d.rows() * self.p1_conv.out_channels);
        self.p1_conv.apply(d, trunk, &mut p1, Output::Replace);
        let mut g1 = SizedBuf::new(d.rows() * self.g1_conv.out_channels);
        self.g1_conv.apply(d, trunk, &mut g1, Output::Replace);
        let mut g1_normed = SizedBuf::new(g1.len());
        self.g1_bn.apply(mask, &g1, &mut g1_normed);
        let g1_concat = pool_rows_gpool(d, mask, &g1_normed);
        let g1_bias = self.gpool_to_bias_mul.apply(d.batch, &g1_concat);
        add_nc_bias(d, &mut p1, &g1_bias);
        let mut p1_normed = SizedBuf::new(p1.len());
        self.p1_bn.apply(mask, &p1, &mut p1_normed);
        let mut policy = vec![0.0; d.rows() * self.p2_conv.out_channels];
        self.p2_conv
            .apply(d, &p1_normed, &mut policy, Output::Replace);

        let mut pass = self.gpool_to_pass_mul.apply(d.batch, &g1_concat);
        if let (Some(bias), Some(act), Some(mul2)) = (
            &self.desc.gpool_to_pass_bias,
            &self.desc.pass_activation,
            &self.gpool_to_pass_mul2,
        ) {
            add_bias(bias, &mut pass);
            activate_all(act, &mut pass);
            pass = mul2.apply(d.batch, &pass);
        }
        (policy, pass.to_vec())
    }
}

/// KataGo `ValueHead`.
struct ValueHead {
    desc: ValueHeadDesc,
    v1_conv: ConvLayer,
    v1_bn: BatchNormLayer,
    v2_mul: MatMulLayer,
    v3_mul: MatMulLayer,
    sv3_mul: MatMulLayer,
    ownership_conv: ConvLayer,
}

impl ValueHead {
    fn new(desc: &ValueHeadDesc, p: LayerOptions) -> Result<Self, ModelError> {
        Ok(Self {
            desc: desc.clone(),
            v1_conv: ConvLayer::with(&desc.v1_conv, p)?,
            v1_bn: BatchNormLayer::new(&desc.v1_bn, &desc.v1_activation),
            v2_mul: MatMulLayer::with(&desc.v2_mul, p.precision),
            v3_mul: MatMulLayer::with(&desc.v3_mul, p.precision),
            sv3_mul: MatMulLayer::with(&desc.sv3_mul, p.precision),
            ownership_conv: ConvLayer::with(&desc.v_ownership_conv, p)?,
        })
    }

    /// The value logits, the score values and the ownership.
    fn apply(&self, d: Dims, mask: &Mask, trunk: &[f32]) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let mut v1 = SizedBuf::new(d.rows() * self.v1_conv.out_channels);
        self.v1_conv.apply(d, trunk, &mut v1, Output::Replace);
        let mut v1_normed = SizedBuf::new(v1.len());
        self.v1_bn.apply(mask, &v1, &mut v1_normed);
        let v1_mean = pool_rows_value_head(d, mask, &v1_normed);
        let mut v2 = self.v2_mul.apply(d.batch, &v1_mean);
        add_bias(&self.desc.v2_bias, &mut v2);
        activate_all(&self.desc.v2_activation, &mut v2);
        let mut value = self.v3_mul.apply(d.batch, &v2);
        add_bias(&self.desc.v3_bias, &mut value);
        let mut score_value = self.sv3_mul.apply(d.batch, &v2);
        add_bias(&self.desc.sv3_bias, &mut score_value);
        let mut ownership = vec![0.0; d.rows() * self.ownership_conv.out_channels];
        self.ownership_conv
            .apply(d, &v1_normed, &mut ownership, Output::Replace);
        (value.to_vec(), score_value.to_vec(), ownership)
    }
}

/// A model ready to evaluate. KataGo `Model` in `eigenbackend.cpp`.
pub(crate) struct Network {
    trunk: Trunk,
    policy_head: PolicyHead,
    value_head: ValueHead,
}

impl Network {
    /// Prepares the layers of a loaded model.
    pub(crate) fn new(desc: &ModelDesc, p: WeightPrecision) -> Result<Self, ModelError> {
        Self::with_options(
            desc,
            LayerOptions {
                precision: p,
                winograd: true,
            },
        )
    }

    /// Prepares the layers of a loaded model, choosing how convolutions are computed.
    pub(crate) fn with_options(desc: &ModelDesc, p: LayerOptions) -> Result<Self, ModelError> {
        Ok(Self {
            trunk: Trunk::new(&desc.trunk, p)?,
            policy_head: PolicyHead::new(&desc.policy_head, p)?,
            value_head: ValueHead::new(&desc.value_head, p)?,
        })
    }

    /// Runs the net on a batch. KataGo `Model::apply`.
    pub(crate) fn apply(&self, input: &NetInput<'_>) -> NetOutput {
        let d = Dims {
            batch: input.batch,
            x_len: input.x_len,
            y_len: input.y_len,
        };
        let num_spatial = input.spatial.len() / d.rows();
        let mask: Vec<f32> = input.spatial.iter().step_by(num_spatial).copied().collect();
        let sum = mask
            .chunks_exact(d.area())
            .map(|m| m.iter().sum())
            .collect();
        let mask = Mask { mask, sum };
        let trunk = self.trunk.apply(d, &mask, input);
        let (policy, policy_pass) = self.policy_head.apply(d, &mask, &trunk);
        let (value, score_value, ownership) = self.value_head.apply(d, &mask, &trunk);
        NetOutput {
            policy,
            policy_pass,
            value,
            score_value,
            ownership,
        }
    }
}

/// A model to run on the CPU. KataGo's Eigen backend.
pub(crate) struct CpuModel<'a> {
    pub(crate) desc: &'a ModelDesc,
    pub(crate) options: LayerOptions,
}

impl LoadedModel for CpuModel<'_> {
    fn desc(&self) -> &ModelDesc {
        self.desc
    }

    fn create_context(
        &self,
        _: &ContextParams,
    ) -> Result<Arc<dyn backend::ComputeContext>, ModelError> {
        Ok(Arc::new(CpuContext {
            net: Network::with_options(self.desc, self.options)?,
            header: self.desc.into(),
        }))
    }
}

/// The layers, which every server thread runs on its own inputs.
struct CpuContext {
    net: Network,
    header: ModelHeader,
}

impl backend::ComputeContext for CpuContext {
    fn name(&self) -> &'static str {
        "CPU"
    }

    fn batch_policy(&self) -> BatchPolicy {
        BatchPolicy::CpuLocal
    }

    fn model_header(&self) -> &ModelHeader {
        &self.header
    }

    fn create_handle(
        self: Arc<Self>,
        _: &HandleParams,
    ) -> Result<Box<dyn backend::ComputeHandle>, BackendError> {
        // The weights may be held in fp16, but the layers compute in f32.
        let run = |c: &Self, input: &NetInput<'_>| Ok(c.net.apply(input));
        Ok(Box::new(SharedHandle::new(self, run, false)))
    }
}

#[cfg(test)]
#[path = "compute_tests.rs"]
mod tests;
