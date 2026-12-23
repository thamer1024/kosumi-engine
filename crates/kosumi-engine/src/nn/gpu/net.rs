//! The whole net on the GPU, layer for layer as [`super::super::compute`] does it on the CPU
//! (KataGo 1.18.1 `cpp/neuralnet/eigenbackend.cpp` and `openclbackend.cpp`).

use std::collections::HashMap;
use std::collections::hash_map::Entry;
use std::sync::{Arc, Mutex, PoisonError};

use super::super::backend::{
    BackendError, BatchPolicy, ComputeContext, ComputeHandle, ContextParams, HandleParams,
    LoadedModel, ModelHeader, NetInput, NetOutput, SharedHandle,
};
use super::super::compute::transformer::RopeTables;
use super::super::desc::{
    Activation, ActivationLayerDesc, BatchNormLayerDesc, Block as BlockDesc, ConvLayerDesc,
    MatBiasLayerDesc, MatMulLayerDesc, ModelDesc, ModelError, PolicyHeadDesc, RmsNormLayerDesc,
    Rope, TransformerAttentionDesc, TransformerFfnDesc, TransformerRmsNormDesc, TrunkDesc,
    TrunkTip, ValueHeadDesc,
};
use super::{BnAct, Buffer, ConvShape, Device, Kernel, Strided};

fn act_code(a: Activation) -> u32 {
    match a {
        Activation::Identity => 0,
        Activation::Relu => 1,
        Activation::Mish => 2,
        Activation::Silu => 3,
        Activation::MishScale8 => 12,
    }
}

/// A size from a model file or a net's shape as a `u32`, as the shaders take them.
fn u(v: impl TryInto<u32>) -> u32 {
    v.try_into().ok().expect("sizes fit in 32 bits")
}

struct Conv {
    ky: u32,
    kx: u32,
    ic: u32,
    oc: u32,
    /// `(y x ic) × oc`, as `compute::ConvLayer` lays them out.
    weights: Buffer,
}

impl Conv {
    fn new(gpu: &dyn Device, desc: &ConvLayerDesc) -> Result<Self, ModelError> {
        if desc.dilation_x != 1 || desc.dilation_y != 1 {
            return Err(ModelError(
                "GPU backend: convolution dilation factors other than 1 are not supported"
                    .to_owned(),
            ));
        }
        let (ys, xs) = (desc.conv_y_size as usize, desc.conv_x_size as usize);
        let (ics, ocs) = (desc.in_channels as usize, desc.out_channels as usize);
        let mut w = vec![0.0; desc.weights.len()];
        for oc in 0..ocs {
            for ic in 0..ics {
                for y in 0..ys {
                    for x in 0..xs {
                        w[((y * xs + x) * ics + ic) * ocs + oc] =
                            desc.weights[((oc * ics + ic) * ys + y) * xs + x];
                    }
                }
            }
        }
        let shape = ConvShape {
            batch: 1,
            y_len: 1,
            x_len: 1,
            ic: u(ics),
            oc: u(ocs),
            ky: u(ys),
            kx: u(xs),
        };
        Ok(Self {
            ky: u(ys),
            kx: u(xs),
            ic: u(ics),
            oc: u(ocs),
            weights: gpu.conv_weights(shape, &w)?,
        })
    }
}

struct Bn {
    c: u32,
    scale: Buffer,
    bias: Buffer,
    act: u32,
}

impl Bn {
    fn new(
        gpu: &dyn Device,
        desc: &BatchNormLayerDesc,
        act: &ActivationLayerDesc,
    ) -> Result<Self, ModelError> {
        Ok(Self {
            c: u(desc.num_channels),
            scale: gpu.upload(&desc.merged_scale)?,
            bias: gpu.upload(&desc.merged_bias)?,
            act: act_code(act.activation),
        })
    }
}

struct Mat {
    ic: u32,
    oc: u32,
    weights: Buffer,
}

impl Mat {
    fn new(gpu: &dyn Device, desc: &MatMulLayerDesc) -> Result<Self, ModelError> {
        Ok(Self {
            ic: u(desc.in_channels),
            oc: u(desc.out_channels),
            weights: gpu.upload(&desc.weights)?,
        })
    }
}

struct Bias {
    c: u32,
    weights: Buffer,
}

impl Bias {
    fn new(gpu: &dyn Device, desc: &MatBiasLayerDesc) -> Result<Self, ModelError> {
        Ok(Self {
            c: u(desc.num_channels),
            weights: gpu.upload(&desc.weights)?,
        })
    }
}

/// An RMSNorm: weight only (mode 0), or with gamma, beta and an activation (modes 1 and 2).
struct Norm {
    c: u32,
    mode: u32,
    epsilon: f32,
    act: u32,
    gamma: Buffer,
    beta: Buffer,
}

impl Norm {
    fn transformer(gpu: &dyn Device, desc: &TransformerRmsNormDesc) -> Result<Self, ModelError> {
        Ok(Self {
            c: u(desc.num_channels),
            mode: 0,
            epsilon: desc.epsilon,
            act: 0,
            gamma: gpu.upload(&desc.weight)?,
            beta: gpu.zeros(1)?,
        })
    }

    fn tip(gpu: &dyn Device, desc: &RmsNormLayerDesc, act: Activation) -> Result<Self, ModelError> {
        Ok(Self {
            c: u(desc.num_channels),
            mode: if desc.spatial { 2 } else { 1 },
            epsilon: desc.epsilon,
            act: act_code(act),
            gamma: gpu.upload(&desc.gamma)?,
            beta: gpu.upload(&desc.beta)?,
        })
    }
}

struct Attention {
    heads: u32,
    kv_heads: u32,
    q_head_dim: u32,
    v_head_dim: u32,
    rope: Rope,
    pre_ln: Norm,
    q: Mat,
    k: Mat,
    v: Mat,
    out: Mat,
    /// The RoPE tables (cos, sin) by board size, on the GPU. Kept for good: a recorded
    /// graph reads them.
    tables: Mutex<HashMap<(u32, u32), (Buffer, Buffer)>>,
}

struct Ffn {
    pre_ln: Norm,
    linear1: Mat,
    gate: Mat,
    linear2: Mat,
}

enum Block {
    Ordinary(Bn, Conv, Bn, Conv),
    GlobalPooling(Box<GPool>),
    Nested(Bn, Conv, Vec<Block>, Bn, Conv),
    Attention(Box<Attention>),
    Ffn(Box<Ffn>),
}

struct GPool {
    pre_bn: Bn,
    regular: Conv,
    gpool_conv: Conv,
    gpool_bn: Bn,
    to_bias: Mat,
    mid_bn: Bn,
    final_conv: Conv,
}

impl Block {
    fn new(gpu: &dyn Device, desc: &BlockDesc) -> Result<Self, ModelError> {
        Ok(match desc {
            BlockDesc::Ordinary(b) => Self::Ordinary(
                Bn::new(gpu, &b.pre_bn, &b.pre_activation)?,
                Conv::new(gpu, &b.regular_conv)?,
                Bn::new(gpu, &b.mid_bn, &b.mid_activation)?,
                Conv::new(gpu, &b.final_conv)?,
            ),
            BlockDesc::GlobalPooling(b) => Self::GlobalPooling(Box::new(GPool {
                pre_bn: Bn::new(gpu, &b.pre_bn, &b.pre_activation)?,
                regular: Conv::new(gpu, &b.regular_conv)?,
                gpool_conv: Conv::new(gpu, &b.gpool_conv)?,
                gpool_bn: Bn::new(gpu, &b.gpool_bn, &b.gpool_activation)?,
                to_bias: Mat::new(gpu, &b.gpool_to_bias_mul)?,
                mid_bn: Bn::new(gpu, &b.mid_bn, &b.mid_activation)?,
                final_conv: Conv::new(gpu, &b.final_conv)?,
            })),
            BlockDesc::NestedBottleneck(b) => Self::Nested(
                Bn::new(gpu, &b.pre_bn, &b.pre_activation)?,
                Conv::new(gpu, &b.pre_conv)?,
                b.blocks
                    .iter()
                    .map(|b| Self::new(gpu, b))
                    .collect::<Result<_, _>>()?,
                Bn::new(gpu, &b.post_bn, &b.post_activation)?,
                Conv::new(gpu, &b.post_conv)?,
            ),
            BlockDesc::TransformerAttention(b) => Self::Attention(Box::new(attention(gpu, b)?)),
            BlockDesc::TransformerFfn(b) => Self::Ffn(Box::new(ffn(gpu, b)?)),
        })
    }
}

fn attention(gpu: &dyn Device, desc: &TransformerAttentionDesc) -> Result<Attention, ModelError> {
    Ok(Attention {
        heads: u(desc.num_heads),
        kv_heads: u(desc.num_kv_heads),
        q_head_dim: u(desc.q_head_dim),
        v_head_dim: u(desc.v_head_dim),
        rope: desc.rope.clone(),
        pre_ln: Norm::transformer(gpu, &desc.pre_ln)?,
        q: Mat::new(gpu, &desc.q_proj)?,
        k: Mat::new(gpu, &desc.k_proj)?,
        v: Mat::new(gpu, &desc.v_proj)?,
        out: Mat::new(gpu, &desc.out_proj)?,
        tables: Mutex::default(),
    })
}

fn ffn(gpu: &dyn Device, desc: &TransformerFfnDesc) -> Result<Ffn, ModelError> {
    let Some(gate) = &desc.linear_gate else {
        return Err(ModelError(
            "Non-SwiGLU transformer FFN is not yet supported in Eigen backend".to_owned(),
        ));
    };
    Ok(Ffn {
        pre_ln: Norm::transformer(gpu, &desc.pre_ln)?,
        linear1: Mat::new(gpu, &desc.linear1)?,
        gate: Mat::new(gpu, gate)?,
        linear2: Mat::new(gpu, &desc.linear2)?,
    })
}

struct MetaEncoder {
    mul1: Mat,
    bias1: Bias,
    act1: u32,
    mul2: Mat,
    bias2: Bias,
    act2: u32,
    mul3: Mat,
}

enum Tip {
    Bn(Bn),
    Norm(Norm),
}

struct Trunk {
    initial_conv: Conv,
    initial_mat_mul: Mat,
    meta: Option<MetaEncoder>,
    blocks: Vec<Block>,
    tip: Tip,
}

impl Trunk {
    fn new(gpu: &dyn Device, desc: &TrunkDesc) -> Result<Self, ModelError> {
        Ok(Self {
            initial_conv: Conv::new(gpu, &desc.initial_conv)?,
            initial_mat_mul: Mat::new(gpu, &desc.initial_mat_mul)?,
            meta: desc
                .sgf_metadata_encoder
                .as_ref()
                .map(|e| -> Result<_, ModelError> {
                    Ok(MetaEncoder {
                        mul1: Mat::new(gpu, &e.mul1)?,
                        bias1: Bias::new(gpu, &e.bias1)?,
                        act1: act_code(e.act1.activation),
                        mul2: Mat::new(gpu, &e.mul2)?,
                        bias2: Bias::new(gpu, &e.bias2)?,
                        act2: act_code(e.act2.activation),
                        mul3: Mat::new(gpu, &e.mul3)?,
                    })
                })
                .transpose()?,
            blocks: desc
                .blocks
                .iter()
                .map(|b| Block::new(gpu, b))
                .collect::<Result<_, _>>()?,
            tip: match &desc.trunk_tip {
                TrunkTip::BatchNorm(bn) => Tip::Bn(Bn::new(gpu, bn, &desc.trunk_tip_activation)?),
                TrunkTip::RmsNorm(n) => {
                    Tip::Norm(Norm::tip(gpu, n, desc.trunk_tip_activation.activation)?)
                }
            },
        })
    }
}

struct PolicyHead {
    p1_conv: Conv,
    g1_conv: Conv,
    g1_bn: Bn,
    to_bias: Mat,
    p1_bn: Bn,
    p2_conv: Conv,
    to_pass: Mat,
    /// Model version 15 on: a bias, an activation and a second matmul after `to_pass`.
    pass2: Option<(Bias, u32, Mat)>,
}

impl PolicyHead {
    fn new(gpu: &dyn Device, desc: &PolicyHeadDesc) -> Result<Self, ModelError> {
        Ok(Self {
            p1_conv: Conv::new(gpu, &desc.p1_conv)?,
            g1_conv: Conv::new(gpu, &desc.g1_conv)?,
            g1_bn: Bn::new(gpu, &desc.g1_bn, &desc.g1_activation)?,
            to_bias: Mat::new(gpu, &desc.gpool_to_bias_mul)?,
            p1_bn: Bn::new(gpu, &desc.p1_bn, &desc.p1_activation)?,
            p2_conv: Conv::new(gpu, &desc.p2_conv)?,
            to_pass: Mat::new(gpu, &desc.gpool_to_pass_mul)?,
            pass2: match (
                &desc.gpool_to_pass_bias,
                &desc.pass_activation,
                &desc.gpool_to_pass_mul2,
            ) {
                (Some(b), Some(a), Some(m)) => Some((
                    Bias::new(gpu, b)?,
                    act_code(a.activation),
                    Mat::new(gpu, m)?,
                )),
                _ => None,
            },
        })
    }
}

struct ValueHead {
    v1_conv: Conv,
    v1_bn: Bn,
    v2_mul: Mat,
    v2_bias: Bias,
    v2_act: u32,
    v3_mul: Mat,
    v3_bias: Bias,
    sv3_mul: Mat,
    sv3_bias: Bias,
    ownership_conv: Conv,
}

impl ValueHead {
    fn new(gpu: &dyn Device, desc: &ValueHeadDesc) -> Result<Self, ModelError> {
        Ok(Self {
            v1_conv: Conv::new(gpu, &desc.v1_conv)?,
            v1_bn: Bn::new(gpu, &desc.v1_bn, &desc.v1_activation)?,
            v2_mul: Mat::new(gpu, &desc.v2_mul)?,
            v2_bias: Bias::new(gpu, &desc.v2_bias)?,
            v2_act: act_code(desc.v2_activation.activation),
            v3_mul: Mat::new(gpu, &desc.v3_mul)?,
            v3_bias: Bias::new(gpu, &desc.v3_bias)?,
            sv3_mul: Mat::new(gpu, &desc.sv3_mul)?,
            sv3_bias: Bias::new(gpu, &desc.sv3_bias)?,
            ownership_conv: Conv::new(gpu, &desc.v_ownership_conv)?,
        })
    }
}

/// A model on a GPU.
pub(crate) struct GpuNet {
    dev: Box<dyn Device>,
    trunk: Trunk,
    policy_head: PolicyHead,
    value_head: ValueHead,
    /// The plans by input shape: one for each evaluation of that shape that may be under
    /// way at once ([`Device::reads_overlap`]).
    running: Mutex<HashMap<PlanKey, Vec<Plan>>>,
}

/// The shape of an evaluation's input.
#[derive(Debug, Clone, Copy, PartialEq, Eq, Hash)]
struct PlanKey {
    batch: usize,
    x_len: usize,
    y_len: usize,
    meta: bool,
}

/// The input buffers of one shape, written anew for each evaluation.
struct Inputs {
    mask: Buffer,
    mask_sum: Buffer,
    spatial: Buffer,
    global: Buffer,
    meta: Option<Buffer>,
}

/// The policy, pass, value, score and ownership outputs.
type Outputs = [Buffer; 5];

/// How one input shape runs: its inputs, its scratch pool (named by `id`) and, from the
/// second evaluation on, a recorded graph where the device has graphs. A graph saves the
/// CPU time of each queued call, which decides small batches.
struct Plan {
    id: u64,
    inputs: Inputs,
    runs: u32,
    /// The recorded graph's outputs.
    graph: Option<Outputs>,
    /// No graph: the device has none or recording failed.
    no_graph: bool,
    /// An evaluation waits for this plan's outputs.
    busy: bool,
}

impl GpuNet {
    /// Uploads the model's weights to `dev`.
    ///
    /// # Errors
    ///
    /// Out of device memory, or a layer this backend does not run.
    pub(crate) fn new(desc: &ModelDesc, dev: Box<dyn Device>) -> Result<Self, ModelError> {
        let gpu = dev.as_ref();
        Ok(Self {
            trunk: Trunk::new(gpu, &desc.trunk)?,
            policy_head: PolicyHead::new(gpu, &desc.policy_head)?,
            value_head: ValueHead::new(gpu, &desc.value_head)?,
            dev,
            running: Mutex::default(),
        })
    }
}

/// A device result.
type R<T> = Result<T, BackendError>;

/// One evaluation being queued.
struct Run<'a> {
    dev: &'a dyn Device,
    batch: u32,
    x_len: u32,
    y_len: u32,
    mask: Buffer,
    mask_sum: Buffer,
}

impl Run<'_> {
    fn area(&self) -> u32 {
        self.x_len * self.y_len
    }

    fn rows(&self) -> u32 {
        self.batch * self.area()
    }

    /// A buffer of `n` floats that the caller overwrites whole.
    fn scratch(&self, n: u32) -> R<Buffer> {
        self.dev.scratch(n as usize)
    }

    /// `out = conv(input)` (or `+=` when `accumulate`).
    fn conv(&self, c: &Conv, input: &Buffer, out: &Buffer, accumulate: bool) -> R<()> {
        self.dev
            .conv(self.shape(c), input, &c.weights, out, accumulate)
    }

    /// `conv(input)` into a new buffer.
    fn conv_new(&self, c: &Conv, input: &Buffer) -> R<Buffer> {
        let out = self.scratch(self.rows() * c.oc)?;
        self.conv(c, input, &out, false)?;
        Ok(out)
    }

    fn shape(&self, c: &Conv) -> ConvShape {
        ConvShape {
            batch: self.batch,
            y_len: self.y_len,
            x_len: self.x_len,
            ic: c.ic,
            oc: c.oc,
            ky: c.ky,
            kx: c.kx,
        }
    }

    /// `conv(bn(input))` into `out`, or added to it when `accumulate`.
    fn bn_conv(&self, b: &Bn, c: &Conv, input: &Buffer, out: &Buffer, accumulate: bool) -> R<()> {
        let bn = BnAct {
            scale: &b.scale,
            bias: &b.bias,
            mask: &self.mask,
            act: b.act,
        };
        let shape = self.shape(c);
        self.dev
            .bn_conv(shape, bn, input, &c.weights, out, accumulate)
    }

    /// `conv(bn(input))` into a new buffer.
    fn bn_conv_new(&self, b: &Bn, c: &Conv, input: &Buffer) -> R<Buffer> {
        let out = self.scratch(self.rows() * c.oc)?;
        self.bn_conv(b, c, input, &out, false)?;
        Ok(out)
    }

    /// `bn(input)` into a new buffer.
    fn bn(&self, b: &Bn, input: &Buffer) -> R<Buffer> {
        let total = self.rows() * b.c;
        let out = self.scratch(total)?;
        self.dev.kernel(
            Kernel::BnAct,
            &[b.c, total, b.act, 0],
            &[input, &b.scale, &b.bias, &self.mask, &out],
            total,
        )?;
        Ok(out)
    }

    /// `rows × m.ic` times the matrix, into a new buffer.
    fn mat(&self, m: &Mat, rows: u32, input: &Buffer) -> R<Buffer> {
        let out = self.scratch(rows * m.oc)?;
        self.dev.matmul(
            (rows, m.oc, m.ic, 1),
            (input, Strided::rows(m.ic)),
            (&m.weights, Strided::rows(m.oc)),
            (&out, Strided::rows(m.oc)),
            false,
        )?;
        Ok(out)
    }

    fn bias_act(&self, values: &Buffer, rows: u32, bias: &Bias, act: u32) -> R<()> {
        let total = rows * bias.c;
        self.dev.kernel(
            Kernel::BiasAct,
            &[bias.c, total, act, 1],
            &[values, &bias.weights],
            total,
        )
    }

    fn add_nc_bias(&self, values: &Buffer, c: u32, bias: &Buffer) -> R<()> {
        let total = self.rows() * c;
        self.dev.kernel(
            Kernel::AddNcBias,
            &[c, self.area(), total, 0],
            &[values, bias],
            total,
        )
    }

    /// Mode 0: `poolRowsGPool`; mode 1: `poolRowsValueHead`. `batch × 3c`.
    fn pool(&self, input: &Buffer, c: u32, mode: u32) -> R<Buffer> {
        let out = self.scratch(self.batch * 3 * c)?;
        self.dev.kernel(
            Kernel::Pool,
            &[c, self.area(), self.batch, mode],
            &[input, &self.mask, &self.mask_sum, &out],
            self.batch * c,
        )?;
        Ok(out)
    }

    fn norm(&self, n: &Norm, input: &Buffer) -> R<Buffer> {
        let rows = self.rows();
        let out = self.scratch(rows * n.c)?;
        self.dev.kernel(
            Kernel::RmsNorm,
            &[
                n.c,
                rows,
                self.area(),
                n.mode,
                n.epsilon.to_bits(),
                n.act,
                0,
                0,
            ],
            &[input, &n.gamma, &n.beta, &self.mask, &out],
            rows,
        )?;
        Ok(out)
    }

    fn add_masked(&self, trunk: &Buffer, out: &Buffer, c: u32) -> R<()> {
        let total = self.rows() * c;
        self.dev.kernel(
            Kernel::AddMasked,
            &[c, total, 0, 0],
            &[trunk, out, &self.mask],
            total,
        )
    }

    /// Adds the block's output to `trunk` (`c` channels).
    fn block(&self, block: &Block, trunk: &Buffer, c: u32) -> R<()> {
        match block {
            Block::Ordinary(bn1, conv1, bn2, conv2) => {
                let mid = self.bn_conv_new(bn1, conv1, trunk)?;
                self.bn_conv(bn2, conv2, &mid, trunk, true)
            }
            Block::GlobalPooling(b) => {
                let normed = self.bn(&b.pre_bn, trunk)?;
                let regular = self.conv_new(&b.regular, &normed)?;
                let gpool = self.conv_new(&b.gpool_conv, &normed)?;
                let gpool2 = self.bn(&b.gpool_bn, &gpool)?;
                let pooled = self.pool(&gpool2, b.gpool_conv.oc, 0)?;
                let bias = self.mat(&b.to_bias, self.batch, &pooled)?;
                self.add_nc_bias(&regular, b.regular.oc, &bias)?;
                self.bn_conv(&b.mid_bn, &b.final_conv, &regular, trunk, true)
            }
            Block::Nested(bn1, conv1, blocks, bn2, conv2) => {
                let mid = self.bn_conv_new(bn1, conv1, trunk)?;
                for b in blocks {
                    self.block(b, &mid, conv1.oc)?;
                }
                self.bn_conv(bn2, conv2, &mid, trunk, true)
            }
            Block::Attention(a) => self.attention(a, trunk, c),
            Block::Ffn(f) => {
                let rows = self.rows();
                let normed = self.norm(&f.pre_ln, trunk)?;
                let hidden = self.mat(&f.linear1, rows, &normed)?;
                let gate = self.mat(&f.gate, rows, &normed)?;
                let total = rows * f.linear1.oc;
                self.dev
                    .kernel(Kernel::Swiglu, &[total, 0, 0, 0], &[&hidden, &gate], total)?;
                let out = self.mat(&f.linear2, rows, &hidden)?;
                self.add_masked(trunk, &out, c)
            }
        }
    }

    fn rope(&self, a: &Attention, data: &Buffer, heads: u32) -> R<()> {
        let mut tables = a.tables.lock().unwrap_or_else(PoisonError::into_inner);
        let size = (self.x_len, self.y_len);
        if let Entry::Vacant(e) = tables.entry(size) {
            let t = RopeTables::new(
                &a.rope,
                a.q_head_dim as usize / 2,
                a.q_head_dim as usize,
                self.x_len as usize,
                self.y_len as usize,
            );
            let cos = self.dev.upload(&t.cos)?;
            e.insert((cos, self.dev.upload(&t.sin)?));
        }
        let (cos, sin) = &tables[&size];
        let total = self.rows() * heads * a.q_head_dim / 2;
        self.dev.kernel(
            Kernel::Rope,
            &[
                total,
                heads,
                a.q_head_dim,
                self.area(),
                a.kv_heads,
                u32::from(matches!(a.rope, Rope::Learnable(_))),
                0,
                0,
            ],
            &[data, cos, sin],
            total,
        )
    }

    fn attention(&self, a: &Attention, trunk: &Buffer, c: u32) -> R<()> {
        let rows = self.rows();
        let seq = self.area();
        let normed = self.norm(&a.pre_ln, trunk)?;
        let q = self.mat(&a.q, rows, &normed)?;
        let k = self.mat(&a.k, rows, &normed)?;
        let v = self.mat(&a.v, rows, &normed)?;
        if !matches!(a.rope, Rope::None) {
            self.rope(a, &q, a.heads)?;
            self.rope(a, &k, a.kv_heads)?;
        }
        let (qhd, vhd) = (a.q_head_dim, a.v_head_dim);
        let (q_total, k_total) = (a.heads * qhd, a.kv_heads * qhd);
        let (v_total, out_total) = (a.kv_heads * vhd, a.heads * vhd);
        let group = a.heads / a.kv_heads;
        let heads = a.heads;
        let attended = self.scratch(rows * out_total)?;
        // scores[n][h][qi][ki]
        let scores = self.scratch(self.batch * heads * seq * seq)?;
        #[expect(clippy::cast_precision_loss, reason = "head dims are small")]
        let scale = 1.0 / (qhd as f32).sqrt();
        let st = |offset, row_stride, col_stride, batch_stride| Strided {
            offset,
            row_stride,
            col_stride,
            batch_stride,
        };
        // Head h = kvh * group + g uses K/V head kvh: one product per position and g covers
        // every kvh at once, as a batch.
        for n in 0..self.batch {
            for g in 0..group {
                // scores[n][h][qi][ki] = Q[n, qi, h] · K[n, ki, kvh]
                self.dev.matmul(
                    (seq, seq, qhd, a.kv_heads),
                    (&q, st(n * seq * q_total + g * qhd, q_total, 1, group * qhd)),
                    (&k, st(n * seq * k_total, 1, k_total, qhd)),
                    (
                        &scores,
                        st((n * heads + g) * seq * seq, seq, 1, group * seq * seq),
                    ),
                    false,
                )?;
            }
        }
        self.dev.kernel(
            Kernel::Softmax,
            &[seq, self.batch, scale.to_bits(), heads],
            &[&scores, &self.mask],
            self.batch * heads * seq,
        )?;
        for n in 0..self.batch {
            for g in 0..group {
                // out[n, qi, h] = Σ scores[n][h][qi][ki] V[n, ki, kvh]
                self.dev.matmul(
                    (seq, vhd, seq, a.kv_heads),
                    (
                        &scores,
                        st((n * heads + g) * seq * seq, seq, 1, group * seq * seq),
                    ),
                    (&v, st(n * seq * v_total, v_total, 1, vhd)),
                    (
                        &attended,
                        st(n * seq * out_total + g * vhd, out_total, 1, group * vhd),
                    ),
                    false,
                )?;
            }
        }
        let out = self.mat(&a.out, rows, &attended)?;
        self.add_masked(trunk, &out, c)
    }

    fn trunk(
        &self,
        t: &Trunk,
        spatial: &Buffer,
        global: &Buffer,
        meta: Option<&Buffer>,
    ) -> R<Buffer> {
        let c = t.initial_conv.oc;
        let trunk = self.conv_new(&t.initial_conv, spatial)?;
        let global_bias = self.mat(&t.initial_mat_mul, self.batch, global)?;
        self.add_nc_bias(&trunk, c, &global_bias)?;
        if let (Some(e), Some(meta)) = (&t.meta, meta) {
            let x = self.mat(&e.mul1, self.batch, meta)?;
            self.bias_act(&x, self.batch, &e.bias1, e.act1)?;
            let x = self.mat(&e.mul2, self.batch, &x)?;
            self.bias_act(&x, self.batch, &e.bias2, e.act2)?;
            let x = self.mat(&e.mul3, self.batch, &x)?;
            self.add_nc_bias(&trunk, c, &x)?;
        }
        for b in &t.blocks {
            self.block(b, &trunk, c)?;
        }
        match &t.tip {
            Tip::Bn(bn) => self.bn(bn, &trunk),
            Tip::Norm(n) => self.norm(n, &trunk),
        }
    }

    fn policy(&self, h: &PolicyHead, trunk: &Buffer) -> R<(Buffer, Buffer)> {
        let p1 = self.conv_new(&h.p1_conv, trunk)?;
        let g1 = self.conv_new(&h.g1_conv, trunk)?;
        let g1_normed = self.bn(&h.g1_bn, &g1)?;
        let g1_concat = self.pool(&g1_normed, h.g1_conv.oc, 0)?;
        let g1_bias = self.mat(&h.to_bias, self.batch, &g1_concat)?;
        self.add_nc_bias(&p1, h.p1_conv.oc, &g1_bias)?;
        let policy = self.bn_conv_new(&h.p1_bn, &h.p2_conv, &p1)?;
        let mut pass = self.mat(&h.to_pass, self.batch, &g1_concat)?;
        if let Some((bias, act, mul2)) = &h.pass2 {
            self.bias_act(&pass, self.batch, bias, *act)?;
            pass = self.mat(mul2, self.batch, &pass)?;
        }
        Ok((policy, pass))
    }

    fn value(&self, h: &ValueHead, trunk: &Buffer) -> R<(Buffer, Buffer, Buffer)> {
        let v1 = self.conv_new(&h.v1_conv, trunk)?;
        let v1_normed = self.bn(&h.v1_bn, &v1)?;
        let v1_mean = self.pool(&v1_normed, h.v1_conv.oc, 1)?;
        let v2 = self.mat(&h.v2_mul, self.batch, &v1_mean)?;
        self.bias_act(&v2, self.batch, &h.v2_bias, h.v2_act)?;
        let value = self.mat(&h.v3_mul, self.batch, &v2)?;
        self.bias_act(&value, self.batch, &h.v3_bias, 0)?;
        let score = self.mat(&h.sv3_mul, self.batch, &v2)?;
        self.bias_act(&score, self.batch, &h.sv3_bias, 0)?;
        let ownership = self.conv_new(&h.ownership_conv, &v1_normed)?;
        Ok((value, score, ownership))
    }
}

/// A model to run on a GPU through wgpu.
pub(crate) struct WgpuModel<'a> {
    pub(crate) desc: &'a ModelDesc,
    /// Compute in fp16 where the adapter can.
    pub(crate) fp16: bool,
}

impl LoadedModel for WgpuModel<'_> {
    fn desc(&self) -> &ModelDesc {
        self.desc
    }

    fn create_context(&self, _: &ContextParams) -> Result<Arc<dyn ComputeContext>, ModelError> {
        let gpu = super::wgpu_dev::Gpu::new(self.fp16)?;
        let using_fp16 = gpu.is_half();
        Ok(Arc::new(GpuContext {
            net: GpuNet::new(self.desc, Box::new(gpu))?,
            header: self.desc.into(),
            using_fp16,
        }))
    }
}

/// The net on the GPU, which keeps a plan for each batch under way and so runs for any server
/// thread.
struct GpuContext {
    net: GpuNet,
    header: ModelHeader,
    using_fp16: bool,
}

impl ComputeContext for GpuContext {
    fn name(&self) -> &'static str {
        self.net.dev.backend_name()
    }

    fn device(&self) -> String {
        self.net.dev.device_name()
    }

    fn batch_policy(&self) -> BatchPolicy {
        BatchPolicy::Dynamic
    }

    fn model_header(&self) -> &ModelHeader {
        &self.header
    }

    fn create_handle(
        self: Arc<Self>,
        _: &HandleParams,
    ) -> Result<Box<dyn ComputeHandle>, BackendError> {
        let using_fp16 = self.using_fp16;
        let run = |c: &Self, input: &NetInput<'_>| c.net.apply(input);
        Ok(Box::new(SharedHandle::new(self, run, using_fp16)))
    }
}

impl GpuNet {
    /// Runs the net on a batch, on a plan no other thread's batch is using.
    ///
    /// # Errors
    ///
    /// The device failed.
    fn apply(&self, input: &NetInput<'_>) -> Result<NetOutput, BackendError> {
        let dev = self.dev.as_ref();
        let area = input.x_len * input.y_len;
        let num_spatial = input.spatial.len() / (input.batch * area);
        let mask: Vec<f32> = input.spatial.iter().step_by(num_spatial).copied().collect();
        let mask_sum: Vec<f32> = mask.chunks_exact(area).map(|m| m.iter().sum()).collect();
        let key = PlanKey {
            batch: input.batch,
            x_len: input.x_len,
            y_len: input.y_len,
            meta: input.meta.is_some(),
        };
        let overlap = dev.reads_overlap();
        let mut plans = self.running.lock().unwrap_or_else(PoisonError::into_inner);
        let id = plans.values().map(Vec::len).sum::<usize>() as u64;
        let shape = plans.entry(key).or_default();
        let slot = match shape.iter().position(|p| !p.busy) {
            Some(slot) => {
                let i = &shape[slot].inputs;
                dev.write(&i.mask, &mask)?;
                dev.write(&i.mask_sum, &mask_sum)?;
                dev.write(&i.spatial, input.spatial)?;
                dev.write(&i.global, input.global)?;
                if let (Some(b), Some(m)) = (&i.meta, input.meta) {
                    dev.write(b, m)?;
                }
                slot
            }
            None => {
                shape.push(Plan {
                    id,
                    inputs: Inputs {
                        mask: dev.upload(&mask)?,
                        mask_sum: dev.upload(&mask_sum)?,
                        spatial: dev.upload(input.spatial)?,
                        global: dev.upload(input.global)?,
                        meta: input.meta.map(|m| dev.upload(m)).transpose()?,
                    },
                    runs: 0,
                    graph: None,
                    no_graph: false,
                    busy: false,
                });
                shape.len() - 1
            }
        };
        let plan = &mut shape[slot];
        dev.use_pool(Some(plan.id));
        let outputs = self.run_plan(key, plan);
        dev.use_pool(None);
        let outputs = outputs?;
        // Where the device allows it, the next evaluation is queued while this one waits for
        // its outputs, on its own plan (KataGo's GPU backends wait holding nothing shared
        // but their own buffers, too).
        let read = if overlap {
            plan.busy = true;
            drop(plans);
            let read = self.read_outputs(input, &outputs);
            let mut plans = self.running.lock().unwrap_or_else(PoisonError::into_inner);
            if let Some(plan) = plans.get_mut(&key).and_then(|s| s.get_mut(slot)) {
                plan.busy = false;
            }
            read
        } else {
            self.read_outputs(input, &outputs)
        };
        let mut read = read?.into_iter();
        let mut next = || read.next().unwrap_or_default();
        Ok(NetOutput {
            policy: next(),
            policy_pass: next(),
            value: next(),
            score_value: next(),
            ownership: next(),
        })
    }
}

impl GpuNet {
    /// Waits for `outputs` and reads them, for `input`'s shape.
    fn read_outputs(&self, input: &NetInput<'_>, outputs: &Outputs) -> R<Vec<Vec<f32>>> {
        let [policy, pass, value, score, ownership] = outputs;
        let rows = input.batch * input.x_len * input.y_len;
        let ph = &self.policy_head;
        let vh = &self.value_head;
        self.dev.read_many(&[
            (policy, rows * ph.p2_conv.oc as usize),
            (pass, input.batch * ph.pass_out() as usize),
            (value, input.batch * vh.v3_mul.oc as usize),
            (score, input.batch * vh.sv3_mul.oc as usize),
            (ownership, rows * vh.ownership_conv.oc as usize),
        ])
    }

    /// Queues one evaluation of `plan`'s inputs: the recorded graph if there is one,
    /// otherwise the layers, recording them first from the second evaluation on.
    fn run_plan(&self, key: PlanKey, plan: &mut Plan) -> R<Outputs> {
        let dev = self.dev.as_ref();
        if let Some(outputs) = &plan.graph {
            dev.replay(plan.id)?;
            return Ok(outputs.clone());
        }
        if plan.runs > 0 && !plan.no_graph {
            let mut recorded = None;
            let inputs = &plan.inputs;
            let captured = dev.capture(plan.id, &mut || {
                recorded = Some(self.forward(key, inputs)?);
                Ok(())
            });
            // A failed recording leaves nothing queued: run without a graph from now on.
            if let (Ok(true), Some(outputs)) = (captured, recorded) {
                dev.replay(plan.id)?;
                plan.graph = Some(outputs.clone());
                return Ok(outputs);
            }
            plan.no_graph = true;
        }
        plan.runs += 1;
        self.forward(key, &plan.inputs)
    }

    /// Queues the layers on `inputs`.
    fn forward(&self, key: PlanKey, inputs: &Inputs) -> R<Outputs> {
        let run = Run {
            dev: self.dev.as_ref(),
            batch: u(key.batch),
            x_len: u(key.x_len),
            y_len: u(key.y_len),
            mask: inputs.mask.clone(),
            mask_sum: inputs.mask_sum.clone(),
        };
        let trunk = run.trunk(
            &self.trunk,
            &inputs.spatial,
            &inputs.global,
            inputs.meta.as_ref(),
        )?;
        let (policy, pass) = run.policy(&self.policy_head, &trunk)?;
        let (value, score, ownership) = run.value(&self.value_head, &trunk)?;
        Ok([policy, pass, value, score, ownership])
    }
}

impl PolicyHead {
    fn pass_out(&self) -> u32 {
        self.pass2
            .as_ref()
            .map_or(self.to_pass.oc, |(_, _, m)| m.oc)
    }
}

#[cfg(test)]
mod tests {
    use super::*;
    use crate::nn::compute::{Network, WeightPrecision};

    /// `reference/model`, or `KOSUMI_MODEL_DIR` where that is missing, as on Windows.
    fn model_dir() -> std::path::PathBuf {
        std::env::var_os("KOSUMI_MODEL_DIR").map_or_else(
            || std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../reference/model"),
            std::path::PathBuf::from,
        )
    }

    /// Inputs for `batch` made-up positions on a `size × size` board in a 19 × 19 net.
    fn inputs(batch: usize, size: usize, meta: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
        let (n, c) = (19, 22);
        let mut spatial = vec![0.0; batch * n * n * c];
        for b in 0..batch {
            for y in 0..n {
                for x in 0..n {
                    let base = ((b * n + y) * n + x) * c;
                    if y < size && x < size {
                        spatial[base] = 1.0;
                        for ch in 1..c {
                            spatial[base + ch] = if (x * 3 + y * 5 + ch * 7 + b) % 4 == 0 {
                                1.0
                            } else {
                                0.0
                            };
                        }
                    }
                }
            }
        }
        let global = (0..batch * 19)
            .map(|i| if i % 5 == 0 { 0.5 } else { 0.0 })
            .collect();
        let meta = (0..batch * meta)
            .map(|i| if i % 7 == 0 { 1.0 } else { 0.0 })
            .collect();
        (spatial, global, meta)
    }

    /// The largest relative difference from the CPU allowed in f32.
    const F32_TOLERANCE: f32 = 2e-3;

    /// The same in fp16, whose 11 bits of mantissa lose about 5e-4 at each layer; as with
    /// fp16 weights on the CPU (`compare_rawnn`), the values drift the most.
    const F16_TOLERANCE: f32 = 5e-2;

    /// Every device built in that opens here, and the difference it is allowed.
    fn devices() -> Vec<(Box<dyn Device>, f32)> {
        let mut devices: Vec<(Box<dyn Device>, f32)> = Vec::new();
        #[cfg(feature = "wgpu")]
        for half in [false, true] {
            match super::super::wgpu_dev::Gpu::new(half) {
                Ok(d) if d.is_half() => devices.push((Box::new(d), F16_TOLERANCE)),
                Ok(d) if !half => devices.push((Box::new(d), F32_TOLERANCE)),
                Ok(_) => eprintln!("no shader-f16, fp16 not checked"),
                Err(e) => eprintln!("no wgpu GPU, not checked: {e}"),
            }
        }
        devices
    }

    fn compare(model: &str, meta_channels: usize) {
        let desc = ModelDesc::load(&model_dir().join(model)).unwrap();
        let cpu = Network::new(&desc, WeightPrecision::F32).unwrap();
        for (dev, tolerance) in devices() {
            let name = format!("{model} on {}", dev.device_name());
            // Both devices record graphs: CUDA Graphs, and wgpu's recorded dispatches.
            let graphs = true;
            let gpu = GpuNet::new(&desc, dev).unwrap();
            compare_on(&name, &cpu, &gpu, meta_channels, tolerance);
            let plans = gpu.running.lock().unwrap();
            assert_eq!(plans.len(), 2, "{name}");
            for plan in plans.values().flatten() {
                assert_eq!(plan.graph.is_some(), graphs, "{name}");
            }
        }
    }

    fn compare_on(model: &str, cpu: &Network, gpu: &GpuNet, meta_channels: usize, tolerance: f32) {
        // Each shape three times over, on other boards: the first evaluation runs the layers,
        // the second records a graph where the device has graphs, the third replays it.
        for (batch, size) in [(1, 19), (1, 9), (1, 13), (3, 9), (3, 19), (3, 13)] {
            let (spatial, global, meta) = inputs(batch, size, meta_channels);
            let input = NetInput {
                batch,
                x_len: 19,
                y_len: 19,
                spatial: &spatial,
                global: &global,
                meta: (meta_channels > 0).then_some(meta.as_slice()),
            };
            let want = cpu.apply(&input);
            let got = gpu.apply(&input).unwrap();
            for (name, w, g) in [
                ("policy", &want.policy, &got.policy),
                ("pass", &want.policy_pass, &got.policy_pass),
                ("value", &want.value, &got.value),
                ("score", &want.score_value, &got.score_value),
                ("ownership", &want.ownership, &got.ownership),
            ] {
                assert_eq!(w.len(), g.len(), "{name}");
                let worst = w
                    .iter()
                    .zip(g)
                    .map(|(a, b)| (a - b).abs() / a.abs().max(1.0))
                    .fold(0.0f32, f32::max);
                eprintln!("{model} batch {batch} {name}: {worst:e}");
                assert!(worst < tolerance, "{model} batch {batch} {name}: {worst}");
            }
        }
    }

    #[test]
    fn b10c128_matches_the_cpu() {
        compare("kata1-b10c128-s1141046784-d204142634.txt.gz", 0);
    }

    /// Threads evaluating at once, each on its own boards in batches of one shape, so that
    /// evaluations overlap where the device allows it: each still gets its own outputs.
    #[test]
    fn evaluations_at_once_match_the_cpu() {
        fn input(board: &(Vec<f32>, Vec<f32>, Vec<f32>)) -> NetInput<'_> {
            NetInput {
                batch: 2,
                x_len: 19,
                y_len: 19,
                spatial: &board.0,
                global: &board.1,
                meta: None,
            }
        }
        let desc =
            ModelDesc::load(&model_dir().join("kata1-b10c128-s1141046784-d204142634.txt.gz"))
                .unwrap();
        let cpu = Network::new(&desc, WeightPrecision::F32).unwrap();
        for (dev, tolerance) in devices() {
            let name = dev.device_name();
            let gpu = GpuNet::new(&desc, dev).unwrap();
            let boards: Vec<_> = [9, 13, 19, 7]
                .iter()
                .map(|&size| inputs(2, size, 0))
                .collect();
            let wants: Vec<_> = boards.iter().map(|b| cpu.apply(&input(b)).policy).collect();
            std::thread::scope(|scope| {
                for (b, want) in boards.iter().zip(&wants) {
                    let (gpu, name) = (&gpu, &name);
                    scope.spawn(move || {
                        for _ in 0..6 {
                            let got = gpu.apply(&input(b)).unwrap().policy;
                            let worst = want
                                .iter()
                                .zip(&got)
                                .map(|(a, b)| (a - b).abs() / a.abs().max(1.0))
                                .fold(0.0f32, f32::max);
                            assert!(worst < tolerance, "{name}: {worst}");
                        }
                    });
                }
            });
        }
    }

    #[test]
    fn transformer_matches_the_cpu() {
        compare("kata1-tf3-b11c768-s11003M-d5973M-7gres.bin.gz", 0);
    }

    #[test]
    fn human_model_matches_the_cpu() {
        compare("b18c384nbt-humanv0.bin.gz", 192);
    }

    /// Where an evaluation spends its time on each device: run with `--ignored --nocapture`
    /// and `KOSUMI_PROFILE_MODEL` naming a model in the model folder.
    #[test]
    #[ignore = "a profile to read, not a check"]
    fn profile() {
        let model = std::env::var("KOSUMI_PROFILE_MODEL")
            .unwrap_or_else(|_| "kata1-tf3-b11c768-s11003M-d5973M-7gres.bin.gz".to_owned());
        let desc = ModelDesc::load(&model_dir().join(&model)).unwrap();
        for (dev, _) in devices() {
            let name = dev.device_name();
            let timed = std::sync::Arc::new(super::super::device_tests::Timed {
                inner: dev,
                times: std::sync::Mutex::default(),
            });
            struct Shared(std::sync::Arc<super::super::device_tests::Timed>);
            impl Device for Shared {
                fn backend_name(&self) -> &'static str {
                    self.0.backend_name()
                }
                fn device_name(&self) -> String {
                    self.0.device_name()
                }
                fn upload(&self, v: &[f32]) -> Result<Buffer, BackendError> {
                    self.0.upload(v)
                }
                fn zeros(&self, n: usize) -> Result<Buffer, BackendError> {
                    self.0.zeros(n)
                }
                fn scratch(&self, n: usize) -> Result<Buffer, BackendError> {
                    self.0.scratch(n)
                }
                fn conv_weights(&self, s: ConvShape, w: &[f32]) -> Result<Buffer, BackendError> {
                    self.0.conv_weights(s, w)
                }
                fn conv(
                    &self,
                    s: ConvShape,
                    x: &Buffer,
                    w: &Buffer,
                    y: &Buffer,
                    acc: bool,
                ) -> Result<(), BackendError> {
                    self.0.conv(s, x, w, y, acc)
                }
                fn matmul(
                    &self,
                    d: (u32, u32, u32, u32),
                    a: (&Buffer, Strided),
                    b: (&Buffer, Strided),
                    c: (&Buffer, Strided),
                    acc: bool,
                ) -> Result<(), BackendError> {
                    self.0.matmul(d, a, b, c, acc)
                }
                fn kernel(
                    &self,
                    k: Kernel,
                    p: &[u32],
                    b: &[&Buffer],
                    n: u32,
                ) -> Result<(), BackendError> {
                    self.0.kernel(k, p, b, n)
                }
                fn read(&self, b: &Buffer, n: usize) -> Result<Vec<f32>, BackendError> {
                    self.0.read(b, n)
                }
                fn write(&self, b: &Buffer, v: &[f32]) -> Result<(), BackendError> {
                    self.0.write(b, v)
                }
            }
            let net = GpuNet::new(&desc, Box::new(Shared(std::sync::Arc::clone(&timed)))).unwrap();
            let (spatial, global, meta) = inputs(1, 19, 192);
            let input = NetInput {
                batch: 1,
                x_len: 19,
                y_len: 19,
                spatial: &spatial,
                global: &global,
                meta: (desc.num_input_meta_channels > 0).then_some(meta.as_slice()),
            };
            net.apply(&input).unwrap();
            timed.times.lock().unwrap().clear();
            let runs = 5;
            for _ in 0..runs {
                net.apply(&input).unwrap();
            }
            let times = timed.times.lock().unwrap();
            let mut rows: Vec<_> = times.iter().collect();
            rows.sort_by(|a, b| b.1.1.total_cmp(&a.1.1));
            let total: f64 = rows.iter().map(|r| r.1.1).sum();
            eprintln!(
                "{model} on {name}: {:.1} ms per evaluation (waiting after each op)",
                total * 1000.0 / f64::from(runs)
            );
            for (label, (count, secs)) in rows.iter().take(25) {
                eprintln!(
                    "{:8.2} ms {:5} x  {label}",
                    secs * 1000.0 / f64::from(runs),
                    count / runs
                );
            }
        }
    }

    /// Time per batch and per position by batch size on each device: run with `--ignored
    /// --nocapture` and `KOSUMI_PROFILE_MODEL` naming a model in the model folder.
    #[test]
    #[ignore = "timings to read, not a check"]
    fn throughput() {
        let model = std::env::var("KOSUMI_PROFILE_MODEL")
            .unwrap_or_else(|_| "b18c384nbt-humanv0.bin.gz".to_owned());
        let desc = ModelDesc::load(&model_dir().join(&model)).unwrap();
        for (dev, _) in devices() {
            let name = dev.device_name();
            let net = GpuNet::new(&desc, dev).unwrap();
            for batch in [1, 4, 8, 16, 32] {
                let (spatial, global, meta) = inputs(batch, 19, 192);
                let input = NetInput {
                    batch,
                    x_len: 19,
                    y_len: 19,
                    spatial: &spatial,
                    global: &global,
                    meta: (desc.num_input_meta_channels > 0).then_some(meta.as_slice()),
                };
                net.apply(&input).unwrap();
                let runs = 20;
                let start = std::time::Instant::now();
                for _ in 0..runs {
                    net.apply(&input).unwrap();
                }
                let ms = start.elapsed().as_secs_f64() * 1000.0 / f64::from(runs);
                #[expect(clippy::cast_precision_loss, reason = "small batches")]
                let per = ms / batch as f64;
                eprintln!(
                    "{model} on {name}: batch {batch:2}: {ms:7.2} ms, {per:6.3} ms a position"
                );
            }
        }
    }
}
