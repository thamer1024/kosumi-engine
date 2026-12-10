//! The plan of a model on Metal Fused: the weights as the kernels read them and the list of
//! steps, built once when the model is loaded. Metal Fused `mf_engine.mm` (`MFEngine::Impl::
//! init`, `addConv` to `buildPlan`), except that a model whose whole net cannot be planned is
//! refused (the caller falls back to wgpu), the weights are shared by every server thread, and
//! each buffer is as wide as the widest step that uses it (DIFFERENCES.md).

use half::f16;

#[cfg(test)]
use super::kernels::cap;
use super::kernels::{self, Kernel};
use super::params::epi;
use crate::nn::compute::transformer::RopeTables;
use crate::nn::desc::{
    Activation, BatchNormLayerDesc, Block, ConvLayerDesc, GlobalPoolingResidualBlockDesc,
    MatBiasLayerDesc, MatMulLayerDesc, ModelDesc, NestedBottleneckResidualBlockDesc,
    ResidualBlockDesc, Rope, SgfMetadataEncoderDesc, TransformerAttentionDesc, TransformerFfnDesc,
    TrunkTip,
};

/// The activation buffers (padded NHWC, fp16). Metal Fused `Buf`.
pub(crate) mod act {
    pub(crate) const IN: usize = 0;
    pub(crate) const TRUNK: usize = 1;
    pub(crate) const MID: usize = 2;
    pub(crate) const H: usize = 3;
    pub(crate) const TMP: usize = 4;
    pub(crate) const G: usize = 5;
    pub(crate) const COUNT: usize = 6;
}

/// The small per-board float buffers `[B][C]`. Metal Fused `FBuf`.
pub(crate) mod fb {
    pub(crate) const POOL: usize = 0;
    pub(crate) const GBIAS: usize = 1;
    pub(crate) const PASSH: usize = 2;
    pub(crate) const PASS: usize = 3;
    pub(crate) const VPOOL: usize = 4;
    pub(crate) const V2: usize = 5;
    pub(crate) const VALUE: usize = 6;
    pub(crate) const SCORE: usize = 7;
    pub(crate) const COUNT: usize = 8;
}

/// The largest head size of `mf_attention` (`MF_ATTN_MAX_HD`).
const ATTN_MAX_HD: i32 = 64;
/// The head size of `mf_attention_tensorops` (`MF_ATTN_TO_D`).
const ATTN_FUSED_HEAD_DIM: i32 = 32;
/// The most keys of `mf_attention_tensorops` (its `LP`).
const ATTN_FUSED_MAX_ROWS: usize = 448;

/// Metal Fused's switches, from its environment variables.
#[derive(Debug, Clone, PartialEq, Eq)]
pub(crate) struct Options {
    /// `MF_KERNELS`: "auto", "tensorops" or "simdgroup".
    pub kernels: Option<String>,
    /// `MF_WIDE`: 64 × 64 tiles for outputs of a multiple of 64 channels.
    pub wide: bool,
    /// `MF_SMALL`: 32 × 64 tiles on the simdgroup path when there are few tiles.
    pub small: bool,
    /// `MF_WINO`: 3 × 3 convolutions by Winograd F(2x2,3x3).
    pub wino: bool,
    /// `MF_SWIGLU2`: the linear-and-SwiGLU kernel on the tensorops path.
    pub swiglu2: bool,
    /// `MF_FUSE`: fold RMSNorm, RoPE and SwiGLU into the matrix products' epilogues.
    pub fuse: bool,
    /// `MF_COMPACT`: run transformer-only nested blocks on the board's points only.
    pub compact: bool,
}

impl Default for Options {
    fn default() -> Self {
        Self {
            kernels: None,
            wide: true,
            small: true,
            wino: true,
            swiglu2: true,
            fuse: true,
            compact: true,
        }
    }
}

impl Options {
    /// The defaults with Metal Fused's environment variables applied.
    pub(crate) fn from_env() -> Self {
        let flag = |name: &str, default: bool| match std::env::var(name) {
            Ok(v) if v.trim() == "0" => false,
            Ok(v) if v.trim() == "1" => true,
            _ => default,
        };
        Self {
            kernels: std::env::var("MF_KERNELS").ok().filter(|k| !k.is_empty()),
            wide: flag("MF_WIDE", true),
            small: flag("MF_SMALL", true),
            wino: flag("MF_WINO", true),
            swiglu2: flag("MF_SWIGLU2", true),
            fuse: flag("MF_FUSE", true),
            compact: flag("MF_COMPACT", true),
        }
    }
}

/// The kernels of the transformer blocks.
#[derive(Debug, Clone)]
pub(crate) struct TransformerKernels {
    pub rmsnorm: Kernel,
    pub rope: Kernel,
    pub attention: Kernel,
    /// `mf_attention`, for shapes the fused attention does not take.
    pub attention_ref: Kernel,
    pub swiglu: Kernel,
    pub rowscale: Kernel,
}

/// The Winograd kernels.
#[derive(Debug, Clone)]
pub(crate) struct WinoKernels {
    pub input: Kernel,
    pub output: Kernel,
    pub gemm: Kernel,
}

/// The kernels picked for a GPU. The kernel fields of Metal Fused `MFEngine::Impl`.
#[derive(Debug, Clone)]
pub(crate) struct Choices {
    pub pack: Kernel,
    pub bn_act: Kernel,
    pub gpool: Kernel,
    pub matvec: Kernel,
    pub unpack: Kernel,
    pub conv: Kernel,
    /// For outputs not a multiple of 8 channels (the policy's and ownership's).
    pub conv_narrow: Kernel,
    /// 64 × 64 tiles, for outputs of a multiple of 64.
    pub conv_wide: Option<Kernel>,
    /// 32 × 64 tiles, when fewer than `small_tile_limit` 64 × 64 tiles would run.
    pub conv_small: Option<Kernel>,
    pub small_tile_limit: usize,
    pub wino: Option<WinoKernels>,
    pub swiglu2: Option<Kernel>,
    pub transformer: Option<TransformerKernels>,
}

impl Choices {
    /// Picks the kernels for a GPU with `caps` and about `gpu_cores` cores, among those
    /// `available` builds. Metal Fused `MFEngine::Impl::init`.
    ///
    /// # Errors
    ///
    /// A kernel the model needs cannot be had.
    pub(crate) fn select(
        caps: u32,
        gpu_cores: u32,
        has_transformer: bool,
        opts: &Options,
        available: &dyn Fn(&'static str) -> bool,
    ) -> Result<Self, String> {
        let forced = opts.kernels.as_deref();
        let pick =
            |op: &str, family: Option<&str>| kernels::select(op, caps, family, forced, available);
        let conv = pick("conv", None)?;
        let family = Some(conv.family);
        let wino = if opts.wino {
            match (
                pick("wino_input", None),
                pick("wino_output", None),
                pick("wino_gemm", family),
            ) {
                (Ok(input), Ok(output), Ok(gemm)) => Some(WinoKernels {
                    input,
                    output,
                    gemm,
                }),
                _ => None,
            }
        } else {
            None
        };
        let transformer = if has_transformer {
            Some(TransformerKernels {
                rmsnorm: pick("rmsnorm", None)?,
                rope: pick("rope", None)?,
                attention: pick("attention", None)?,
                attention_ref: pick("attention", Some("simdgroup"))?,
                swiglu: pick("swiglu", None)?,
                rowscale: pick("rms_rowscale", None)?,
            })
        } else {
            None
        };
        Ok(Self {
            pack: pick("pack_input", None)?,
            bn_act: pick("bn_act_mask", None)?,
            gpool: pick("gpool", None)?,
            matvec: pick("matvec", None)?,
            unpack: pick("unpack_spatial", None)?,
            conv_narrow: pick("conv", Some("simdgroup")).unwrap_or_else(|_| conv.clone()),
            conv_wide: if opts.wide {
                pick("conv_wide", family).ok()
            } else {
                None
            },
            conv_small: if conv.family == "simdgroup" && opts.small {
                pick("conv_small", Some("simdgroup")).ok()
            } else {
                None
            },
            small_tile_limit: 5 * gpu_cores as usize,
            swiglu2: if conv.family == "tensorops" && opts.swiglu2 {
                pick("linear_swiglu", None).ok()
            } else {
                None
            },
            conv,
            wino,
            transformer,
        })
    }

    /// Every kernel picked, to check the device can run them.
    pub(crate) fn all(&self) -> Vec<&Kernel> {
        let mut all = vec![
            &self.pack,
            &self.bn_act,
            &self.gpool,
            &self.matvec,
            &self.unpack,
            &self.conv,
            &self.conv_narrow,
        ];
        all.extend(self.conv_wide.iter());
        all.extend(self.conv_small.iter());
        all.extend(self.swiglu2.iter());
        if let Some(w) = &self.wino {
            all.extend([&w.input, &w.output, &w.gemm]);
        }
        if let Some(t) = &self.transformer {
            all.extend([
                &t.rmsnorm,
                &t.rope,
                &t.attention,
                &t.attention_ref,
                &t.swiglu,
                &t.rowscale,
            ]);
        }
        all
    }
}

/// Host memory to upload as one weight buffer.
#[derive(Debug, Clone, PartialEq)]
pub(crate) enum HostBuf {
    Half(Vec<f16>),
    Float(Vec<f32>),
}

impl HostBuf {
    /// Its size in bytes.
    pub(crate) fn bytes(&self) -> usize {
        match self {
            Self::Half(v) => v.len() * 2,
            Self::Float(v) => v.len() * 4,
        }
    }
}

/// A convolution or linear layer's weights: `[tap][cin][cout]` fp16 (`w`), and for a 3 × 3
/// convolution run by Winograd, `[16][cin][cout]` (`wino`). Metal Fused `ConvW`.
#[derive(Debug, Clone)]
pub(crate) struct ConvW {
    pub w: Option<usize>,
    pub wino: Option<usize>,
    pub cin: usize,
    pub cout: usize,
    pub ksize: usize,
    /// `[W1 | Wg]` side by side, for `mf_linear_swiglu_tensorops`.
    pub swiglu2: bool,
}

/// A merged BatchNorm and its activation. Metal Fused `BnW`.
#[derive(Debug, Clone)]
pub(crate) struct BnW {
    pub scale: usize,
    pub bias: usize,
    pub ch: usize,
    pub act: i32,
}

/// A small matrix in f32, `inC × outC`. Metal Fused `MatW`.
#[derive(Debug, Clone)]
pub(crate) struct MatW {
    pub w: usize,
    pub bias: Option<usize>,
    pub in_c: usize,
    pub out_c: usize,
    pub act: i32,
}

/// An RMSNorm. Metal Fused `RmsW`; the weight is uploaded only when it is not folded into
/// the next layer.
#[derive(Debug, Clone)]
pub(crate) struct RmsW {
    pub w: Option<usize>,
    pub ch: usize,
    pub eps: f32,
}

/// An attention layer. Metal Fused `AttnW`.
#[derive(Debug, Clone)]
pub(crate) struct AttnW {
    /// The RoPE tables `[tableHeads][numPairs][H*W]`, when it rotates.
    pub cos_sin: Option<(usize, usize)>,
    pub num_heads: usize,
    pub num_kv_heads: usize,
    pub qhd: usize,
    pub vhd: usize,
    pub num_pairs: usize,
    pub table_heads: usize,
    /// Runs on `mf_attention_tensorops` (head size 32 and up to 448 rows a board).
    pub fused: bool,
}

/// What a step does. Metal Fused `StepKind`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) enum StepKind {
    /// `in → out`; `flags` 1 adds `GBIAS` as a bias for each board.
    BnAct,
    /// `in → out`, `flags` the `MF_EPI_*` bits, `aux` the RoPE's attention layer.
    Conv,
    /// Activation buffer `in` → float buffer `out`; `idx` the channels, `flags` the mode (0
    /// global pooling, 1 value head).
    Pool,
    /// Float buffer `in` → float buffer `out`; `idx` the matrix.
    MatVec,
    /// Activation buffer `in` → output `out` (0 policy, 1 ownership); `idx` the channels.
    Unpack,
    /// `in → out`; `idx` the RMSNorm.
    RmsNorm,
    /// On `in` (Q, K, V) in place; `idx` the attention layer.
    Rope,
    /// `in` (Q, K, V) → `out`; `idx` the attention layer.
    Attention,
    /// `in` (`[linear1 | gate]`) → `out`; `idx` the width F.
    SwiGlu,
    /// The rows' RMSNorm scales of `in` → the row-scale buffer; `idx` the RMSNorm.
    RowScale,
}

/// One step of the plan. Metal Fused `Step`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub(crate) struct Step {
    pub kind: StepKind,
    pub input: usize,
    pub out: usize,
    pub idx: usize,
    pub flags: i32,
    pub aux: Option<usize>,
    /// The input is compact (only the board's points, `H*W` rows a board).
    pub compact: bool,
}

impl Step {
    fn new(kind: StepKind, input: usize, out: usize, idx: usize, flags: i32) -> Self {
        Self {
            kind,
            input,
            out,
            idx,
            flags,
            aux: None,
            compact: false,
        }
    }
}

/// The bias for each board from the global inputs, computed on the CPU: the trunk's
/// `initialMatMul` and the SGF metadata encoder.
#[derive(Debug, Clone)]
pub(crate) struct GlobalBias {
    initial: MatMulLayerDesc,
    meta: Option<SgfMetadataEncoderDesc>,
}

/// An activation buffer and a row width.
type BufWidth = (usize, usize);

/// A model planned for Metal Fused.
#[derive(Debug)]
pub(crate) struct Program {
    pub choices: Choices,
    pub nn_x: usize,
    pub nn_y: usize,
    /// Padding around each board (the largest kernel radius).
    pub p: usize,
    pub ph: usize,
    pub pw: usize,
    /// Zero rows before and after the boards.
    pub guard: usize,
    /// `PH * PW`.
    pub board_rows: usize,
    pub in_c: usize,
    /// The input's row width, `in_c` rounded up to 8.
    pub in_ld: usize,
    pub trunk_c: usize,
    pub policy_c: usize,
    pub num_score_c: usize,
    pub num_global: usize,
    pub num_meta: usize,
    pub steps: Vec<Step>,
    pub weights: Vec<HostBuf>,
    pub convs: Vec<ConvW>,
    pub bns: Vec<BnW>,
    pub mats: Vec<MatW>,
    pub rmss: Vec<RmsW>,
    pub attns: Vec<AttnW>,
    /// The row width of each activation buffer.
    pub act_width: [usize; act::COUNT],
    /// The width of each float buffer.
    pub float_width: [usize; fb::COUNT],
    pub wino_max_cin: usize,
    pub wino_max_cout: usize,
    pub num_compact_blocks: usize,
    pub global: GlobalBias,
    fuse: bool,
    compact_ok: bool,
}

/// KataGo's activation numbers (`activations.h`), as the kernels take them.
fn act_id(a: Activation) -> i32 {
    match a {
        Activation::Identity => 0,
        Activation::Relu => 1,
        Activation::Mish => 2,
        Activation::Silu => 3,
        Activation::MishScale8 => 12,
    }
}

/// A count from a model file, which are all small and not negative.
fn us(v: i32) -> usize {
    usize::try_from(v).unwrap_or(0)
}

/// `bn`'s merged scale and bias. Metal Fused `mergedBN`.
fn merged_bn(bn: &BatchNormLayerDesc) -> (Vec<f32>, Vec<f32>) {
    if !bn.merged_scale.is_empty() && !bn.merged_bias.is_empty() {
        return (bn.merged_scale.clone(), bn.merged_bias.clone());
    }
    let n = us(bn.num_channels);
    let mut scale = vec![0.0; n];
    let mut bias = vec![0.0; n];
    for c in 0..n {
        let sc = bn.scale.get(c).copied().unwrap_or(1.0);
        let bi = bn.bias.get(c).copied().unwrap_or(0.0);
        scale[c] = sc / (bn.variance[c] + bn.epsilon).sqrt();
        bias[c] = bi - scale[c] * bn.mean[c];
    }
    (scale, bias)
}

/// Winograd F(2x2,3x3)'s G.
const WINO_G: [[f32; 3]; 4] = [
    [1.0, 0.0, 0.0],
    [0.5, 0.5, 0.5],
    [0.5, -0.5, 0.5],
    [0.0, 0.0, 1.0],
];

impl Program {
    /// Plans `desc` for a net of `nn_x × nn_y` with `choices`.
    ///
    /// # Errors
    ///
    /// Some part of the net is not one Metal Fused runs, with which.
    pub(crate) fn new(
        desc: &ModelDesc,
        nn_x: usize,
        nn_y: usize,
        choices: Choices,
        opts: &Options,
    ) -> Result<Self, String> {
        let ic = &desc.trunk.initial_conv;
        if ic.conv_y_size != ic.conv_x_size
            || ic.conv_y_size % 2 != 1
            || ic.dilation_y != 1
            || ic.dilation_x != 1
        {
            return Err("unsupported initial conv shape".to_owned());
        }
        if ic.weights.is_empty() {
            return Err("model weights were released".to_owned());
        }
        let p = (us(ic.conv_y_size) / 2).max(1);
        let (ph, pw) = (nn_y + 2 * p, nn_x + 2 * p);
        let in_c = us(desc.num_input_channels);
        let mut prog = Self {
            choices,
            nn_x,
            nn_y,
            p,
            ph,
            pw,
            guard: p * pw + p + 1,
            board_rows: ph * pw,
            in_c,
            in_ld: in_c.div_ceil(8) * 8,
            trunk_c: us(ic.out_channels),
            policy_c: 0,
            num_score_c: 0,
            num_global: us(desc.num_input_global_channels),
            num_meta: us(desc.num_input_meta_channels),
            steps: Vec::new(),
            weights: Vec::new(),
            convs: Vec::new(),
            bns: Vec::new(),
            mats: Vec::new(),
            rmss: Vec::new(),
            attns: Vec::new(),
            act_width: [0; act::COUNT],
            float_width: [0; fb::COUNT],
            wino_max_cin: 0,
            wino_max_cout: 0,
            num_compact_blocks: 0,
            global: GlobalBias {
                initial: desc.trunk.initial_mat_mul.clone(),
                meta: if desc.meta_encoder_version > 0 {
                    desc.trunk.sgf_metadata_encoder.clone()
                } else {
                    None
                },
            },
            fuse: opts.fuse,
            compact_ok: opts.compact,
        };
        let c = prog.add_conv(ic, prog.in_ld);
        prog.steps.push(Step::new(
            StepKind::Conv,
            act::IN,
            act::TRUNK,
            c,
            epi::BOARD_BIAS,
        ));
        for (i, block) in desc.trunk.blocks.iter().enumerate() {
            if !prog.plan_block(block, act::TRUNK) {
                return Err(format!("block {i} (unsupported block kind or shape)"));
            }
        }
        prog.plan_heads(desc)
            .map_err(|why| format!("heads ({why})"))?;
        prog.drop_unused_direct_weights();
        prog.size_buffers();
        Ok(prog)
    }

    fn push_weights(&mut self, buf: HostBuf) -> usize {
        self.weights.push(buf);
        self.weights.len() - 1
    }

    fn use_wino(&self) -> bool {
        self.choices.wino.is_some()
    }

    /// A convolution's weights: OIHW f32 → `[tap][cin padded][cout]` fp16, and the Winograd
    /// `U[ξ][cin][cout] = (G g Gᵀ)[ξ]` for a 3 × 3. Metal Fused `addConv`.
    fn add_conv(&mut self, cv: &ConvLayerDesc, cin_padded: usize) -> usize {
        let k = us(cv.conv_y_size);
        let taps = k * k;
        let (cin, cout) = (us(cv.in_channels), us(cv.out_channels));
        let mut dst = vec![f16::ZERO; taps * cin_padded * cout];
        for oc in 0..cout {
            for c in 0..cin {
                for t in 0..taps {
                    dst[(t * cin_padded + c) * cout + oc] =
                        f16::from_f32(cv.weights[(oc * cin + c) * taps + t]);
                }
            }
        }
        let w = Some(self.push_weights(HostBuf::Half(dst)));
        let mut wino = None;
        if self.use_wino() && k == 3 {
            let mut u = vec![f16::ZERO; 16 * cin_padded * cout];
            for oc in 0..cout {
                for c in 0..cin {
                    let g = &cv.weights[(oc * cin + c) * 9..][..9];
                    let mut tmp = [[0.0f32; 3]; 4];
                    for (r, row) in tmp.iter_mut().enumerate() {
                        for (x, v) in row.iter_mut().enumerate() {
                            *v = WINO_G[r][0] * g[x]
                                + WINO_G[r][1] * g[3 + x]
                                + WINO_G[r][2] * g[6 + x];
                        }
                    }
                    for (r, row) in tmp.iter().enumerate() {
                        for (x, gx) in WINO_G.iter().enumerate() {
                            u[((r * 4 + x) * cin_padded + c) * cout + oc] =
                                f16::from_f32(row[0] * gx[0] + row[1] * gx[1] + row[2] * gx[2]);
                        }
                    }
                }
            }
            wino = Some(self.push_weights(HostBuf::Half(u)));
            self.wino_max_cin = self.wino_max_cin.max(cin_padded);
            self.wino_max_cout = self.wino_max_cout.max(cout);
        }
        self.convs.push(ConvW {
            w,
            wino,
            cin: cin_padded,
            cout,
            ksize: k,
            swiglu2: false,
        });
        self.convs.len() - 1
    }

    /// Metal Fused `addBn`.
    fn add_bn(&mut self, bn: &BatchNormLayerDesc, a: Activation) -> usize {
        let (scale, bias) = merged_bn(bn);
        let scale = self.push_weights(HostBuf::Float(scale));
        let bias = self.push_weights(HostBuf::Float(bias));
        self.bns.push(BnW {
            scale,
            bias,
            ch: us(bn.num_channels),
            act: act_id(a),
        });
        self.bns.len() - 1
    }

    /// Metal Fused `addMat`.
    fn add_mat(
        &mut self,
        m: &MatMulLayerDesc,
        bias: Option<&MatBiasLayerDesc>,
        a: Activation,
    ) -> usize {
        let w = self.push_weights(HostBuf::Float(m.weights.clone()));
        let bias = bias.map(|b| self.push_weights(HostBuf::Float(b.weights.clone())));
        self.mats.push(MatW {
            w,
            bias,
            in_c: us(m.in_channels),
            out_c: us(m.out_channels),
            act: act_id(a),
        });
        self.mats.len() - 1
    }

    /// Linear layers side by side as a 1 × 1 convolution `[cin][Σcout]` fp16. `in_scale`
    /// folds a scale for each input channel into the weights (an RMSNorm's weight);
    /// `interleave` puts two layers' columns in turn (for SwiGLU's epilogue); the first
    /// `scale_cols` columns are multiplied by `col_scale` (attention's 1/√d into Q). Metal
    /// Fused `addLinear`.
    fn add_linear(
        &mut self,
        ms: &[&MatMulLayerDesc],
        in_scale: Option<&[f32]>,
        interleave: bool,
        (scale_cols, col_scale): (usize, f32),
    ) -> usize {
        let cin = us(ms[0].in_channels);
        let cout: usize = ms.iter().map(|m| us(m.out_channels)).sum();
        let mut dst = vec![f16::ZERO; cin * cout];
        let mut col0 = 0;
        for (mi, m) in ms.iter().enumerate() {
            let mo = us(m.out_channels);
            for i in 0..cin {
                let sc = in_scale.map_or(1.0, |s| s[i]);
                for o in 0..mo {
                    let col = if interleave { 2 * o + mi } else { col0 + o };
                    let cs = if col < scale_cols { col_scale } else { 1.0 };
                    dst[i * cout + col] = f16::from_f32(m.weights[i * mo + o] * sc * cs);
                }
            }
            col0 += mo;
        }
        let w = Some(self.push_weights(HostBuf::Half(dst)));
        self.convs.push(ConvW {
            w,
            wino: None,
            cin,
            cout,
            ksize: 1,
            swiglu2: false,
        });
        self.convs.len() - 1
    }

    fn step_bn_act(
        &mut self,
        bn: &BatchNormLayerDesc,
        a: Activation,
        input: usize,
        out: usize,
        board_bias: bool,
    ) {
        let idx = self.add_bn(bn, a);
        self.steps.push(Step::new(
            StepKind::BnAct,
            input,
            out,
            idx,
            i32::from(board_bias),
        ));
    }

    fn step_conv(&mut self, cv: &ConvLayerDesc, input: usize, out: usize, flags: i32) {
        let idx = self.add_conv(cv, us(cv.in_channels));
        self.steps
            .push(Step::new(StepKind::Conv, input, out, idx, flags));
    }

    fn step_pool(&mut self, input: usize, out: usize, ch: usize, value_head: bool) {
        self.steps.push(Step::new(
            StepKind::Pool,
            input,
            out,
            ch,
            i32::from(value_head),
        ));
    }

    fn step_mat_vec(
        &mut self,
        m: &MatMulLayerDesc,
        bias: Option<&MatBiasLayerDesc>,
        a: Activation,
        input: usize,
        out: usize,
    ) {
        let idx = self.add_mat(m, bias, a);
        self.steps
            .push(Step::new(StepKind::MatVec, input, out, idx, 0));
    }

    /// Metal Fused `convSupported`.
    fn conv_supported(&self, cv: &ConvLayerDesc) -> bool {
        cv.conv_y_size == cv.conv_x_size
            && cv.conv_y_size % 2 == 1
            && us(cv.conv_y_size) / 2 <= self.p
            && cv.dilation_y == 1
            && cv.dilation_x == 1
            && !cv.weights.is_empty()
    }

    /// An ordinary residual block: `x += conv2(norm2(conv1(norm1(x))))`. Metal Fused
    /// `planResidual`.
    fn plan_residual(&mut self, d: &ResidualBlockDesc, x: usize) -> bool {
        if !self.conv_supported(&d.regular_conv) || !self.conv_supported(&d.final_conv) {
            return false;
        }
        self.step_bn_act(&d.pre_bn, d.pre_activation.activation, x, act::TMP, false);
        self.step_conv(&d.regular_conv, act::TMP, act::H, 0);
        self.step_bn_act(
            &d.mid_bn,
            d.mid_activation.activation,
            act::H,
            act::TMP,
            false,
        );
        self.step_conv(&d.final_conv, act::TMP, x, epi::RESIDUAL);
        true
    }

    /// A global pooling block; the pooled bias is added in the mid BatchNorm's kernel. Metal
    /// Fused `planGpool`.
    fn plan_gpool(&mut self, d: &GlobalPoolingResidualBlockDesc, x: usize) -> bool {
        let g = us(d.gpool_conv.out_channels);
        let r = d.regular_conv.out_channels;
        if !self.conv_supported(&d.regular_conv)
            || !self.conv_supported(&d.gpool_conv)
            || !self.conv_supported(&d.final_conv)
        {
            return false;
        }
        let m = &d.gpool_to_bias_mul;
        if us(m.in_channels) != 3 * g || m.out_channels != r || m.weights.is_empty() {
            return false;
        }
        self.step_bn_act(&d.pre_bn, d.pre_activation.activation, x, act::TMP, false);
        self.step_conv(&d.regular_conv, act::TMP, act::H, 0);
        self.step_conv(&d.gpool_conv, act::TMP, act::G, 0);
        self.step_bn_act(
            &d.gpool_bn,
            d.gpool_activation.activation,
            act::G,
            act::G,
            false,
        );
        self.step_pool(act::G, fb::POOL, g, false);
        self.step_mat_vec(m, None, Activation::Identity, fb::POOL, fb::GBIAS);
        self.step_bn_act(
            &d.mid_bn,
            d.mid_activation.activation,
            act::H,
            act::TMP,
            true,
        );
        self.step_conv(&d.final_conv, act::TMP, x, epi::RESIDUAL);
        true
    }

    fn add_rms(&mut self, weight: &[f32], eps: f32, keep_weight: bool) -> usize {
        let w = keep_weight.then(|| self.push_weights(HostBuf::Float(weight.to_vec())));
        self.rmss.push(RmsW {
            w,
            ch: weight.len(),
            eps,
        });
        self.rmss.len() - 1
    }

    /// An attention block: `t = RMSNorm(x); [q|k|v] = t·[Wq|Wk|Wv]; RoPE; attention;
    /// x += a·Wo`, with work in TMP, H (Q, K, V) and G. Metal Fused `planAttention`.
    fn plan_attention(&mut self, d: &TransformerAttentionDesc, x: usize) -> bool {
        let c = d.q_proj.in_channels;
        if [&d.q_proj, &d.k_proj, &d.v_proj, &d.out_proj]
            .iter()
            .any(|m| m.weights.is_empty())
        {
            return false;
        }
        if d.num_kv_heads <= 0 || d.num_heads % d.num_kv_heads != 0 {
            return false;
        }
        if d.q_head_dim > ATTN_MAX_HD || d.v_head_dim > ATTN_MAX_HD || d.q_head_dim % 2 != 0 {
            return false;
        }
        if d.pre_ln.num_channels != c
            || d.out_proj.out_channels != c
            || d.out_proj.in_channels != d.num_heads * d.v_head_dim
        {
            return false;
        }
        let Some(tk) = &self.choices.transformer else {
            return false;
        };
        let fused_kernel = tk.attention.family == "tensorops";
        let ri = self.add_rms(&d.pre_ln.weight, d.pre_ln.epsilon, !self.fuse);
        let (qhd, vhd) = (us(d.q_head_dim), us(d.v_head_dim));
        let rope = !matches!(d.rope, Rope::None);
        let cos_sin = rope.then(|| {
            let t = RopeTables::new(&d.rope, qhd / 2, qhd, self.nn_x, self.nn_y);
            let cos = self.push_weights(HostBuf::Float(t.cos));
            let sin = self.push_weights(HostBuf::Float(t.sin));
            (cos, sin)
        });
        self.attns.push(AttnW {
            cos_sin,
            num_heads: us(d.num_heads),
            num_kv_heads: us(d.num_kv_heads),
            qhd,
            vhd,
            num_pairs: qhd / 2,
            table_heads: if matches!(d.rope, Rope::Learnable(_)) {
                us(d.num_kv_heads)
            } else {
                1
            },
            fused: fused_kernel
                && d.q_head_dim == ATTN_FUSED_HEAD_DIM
                && d.v_head_dim == ATTN_FUSED_HEAD_DIM
                && self.board_rows <= ATTN_FUSED_MAX_ROWS,
        });
        let ai = self.attns.len() - 1;
        // 1/√d goes into Q's weights (RoPE is linear, so the order does not matter); the
        // attention kernels get scale 1.
        let q_cols = us(d.num_heads) * qhd;
        #[expect(clippy::cast_precision_loss, reason = "head sizes are small")]
        let q_scale = 1.0 / (qhd as f32).sqrt();
        let qkv = [&d.q_proj, &d.k_proj, &d.v_proj];
        if self.fuse {
            self.steps.push(Step::new(StepKind::RowScale, x, 0, ri, 0));
            let ci = self.add_linear(&qkv, Some(&d.pre_ln.weight), false, (q_cols, q_scale));
            let mut s = Step::new(
                StepKind::Conv,
                x,
                act::H,
                ci,
                epi::ROWSCALE | if rope { epi::ROPE } else { 0 },
            );
            s.aux = Some(ai);
            self.steps.push(s);
        } else {
            self.steps
                .push(Step::new(StepKind::RmsNorm, x, act::TMP, ri, 0));
            let ci = self.add_linear(&qkv, None, false, (q_cols, q_scale));
            self.steps
                .push(Step::new(StepKind::Conv, act::TMP, act::H, ci, 0));
            if rope {
                self.steps
                    .push(Step::new(StepKind::Rope, act::H, act::H, ai, 0));
            }
        }
        self.steps
            .push(Step::new(StepKind::Attention, act::H, act::G, ai, 0));
        let ci = self.add_linear(&[&d.out_proj], None, false, (0, 1.0));
        self.steps
            .push(Step::new(StepKind::Conv, act::G, x, ci, epi::RESIDUAL));
        true
    }

    /// A SwiGLU FFN block: `t = RMSNorm(x); [a|g] = t·[W1|Wg]; h = silu(a)*g; x += h·W2`.
    /// Metal Fused `planFFN`.
    fn plan_ffn(&mut self, d: &TransformerFfnDesc, x: usize) -> bool {
        let Some(gate) = &d.linear_gate else {
            return false;
        };
        if d.linear1.weights.is_empty() || gate.weights.is_empty() || d.linear2.weights.is_empty() {
            return false;
        }
        let (c, f) = (d.num_channels, d.ffn_channels);
        if d.linear1.out_channels != f
            || gate.out_channels != f
            || d.linear2.in_channels != f
            || d.linear2.out_channels != c
        {
            return false;
        }
        let ri = self.add_rms(&d.pre_ln.weight, d.pre_ln.epsilon, !self.fuse);
        let pair = [&d.linear1, gate];
        if self.fuse {
            self.steps.push(Step::new(StepKind::RowScale, x, 0, ri, 0));
            let flags = epi::ROWSCALE | epi::SWIGLU;
            if self.choices.swiglu2.is_some() && us(f).is_multiple_of(64) {
                let ci = self.add_linear(&pair, Some(&d.pre_ln.weight), false, (0, 1.0));
                self.convs[ci].swiglu2 = true;
                self.steps
                    .push(Step::new(StepKind::Conv, x, act::G, ci, flags));
            } else {
                let ci = self.add_linear(&pair, Some(&d.pre_ln.weight), true, (0, 1.0));
                self.steps
                    .push(Step::new(StepKind::Conv, x, act::G, ci, flags));
            }
        } else {
            self.steps
                .push(Step::new(StepKind::RmsNorm, x, act::TMP, ri, 0));
            let ci = self.add_linear(&pair, None, false, (0, 1.0));
            self.steps
                .push(Step::new(StepKind::Conv, act::TMP, act::H, ci, 0));
            self.steps
                .push(Step::new(StepKind::SwiGlu, act::H, act::G, us(f), 0));
        }
        let ci = self.add_linear(&[&d.linear2], None, false, (0, 1.0));
        self.steps
            .push(Step::new(StepKind::Conv, act::G, x, ci, epi::RESIDUAL));
        true
    }

    /// A nested bottleneck block. Transformer blocks alone inside, between 1 × 1 convolutions,
    /// run compact. Metal Fused `planBlock`'s nested part (nesting deeper is not taken).
    fn plan_nested(&mut self, nb: &NestedBottleneckResidualBlockDesc) -> bool {
        if !self.conv_supported(&nb.pre_conv) || !self.conv_supported(&nb.post_conv) {
            return false;
        }
        let compact = self.compact_ok
            && nb.pre_conv.conv_y_size == 1
            && nb.post_conv.conv_y_size == 1
            && nb.pre_conv.out_channels % 2 == 0
            && nb.post_conv.out_channels % 2 == 0
            && !nb.blocks.is_empty()
            && nb
                .blocks
                .iter()
                .all(|b| matches!(b, Block::TransformerAttention(_) | Block::TransformerFfn(_)));
        self.step_bn_act(
            &nb.pre_bn,
            nb.pre_activation.activation,
            act::TRUNK,
            act::TMP,
            false,
        );
        let to_compact = if compact { epi::TO_COMPACT } else { 0 };
        self.step_conv(&nb.pre_conv, act::TMP, act::MID, to_compact);
        let inner_start = self.steps.len();
        for inner in &nb.blocks {
            if !self.plan_block(inner, act::MID) {
                return false;
            }
        }
        self.step_bn_act(
            &nb.post_bn,
            nb.post_activation.activation,
            act::MID,
            act::TMP,
            false,
        );
        let to_padded = if compact { epi::TO_PADDED } else { 0 };
        self.step_conv(
            &nb.post_conv,
            act::TMP,
            act::TRUNK,
            epi::RESIDUAL | to_padded,
        );
        if compact {
            for s in &mut self.steps[inner_start..] {
                s.compact = true;
            }
            self.num_compact_blocks += 1;
        }
        true
    }

    /// Plans one block on `x`. Metal Fused `planBlock`.
    fn plan_block(&mut self, block: &Block, x: usize) -> bool {
        match block {
            Block::Ordinary(d) => self.plan_residual(d, x),
            Block::GlobalPooling(d) => self.plan_gpool(d, x),
            Block::TransformerAttention(d) => self.plan_attention(d, x),
            Block::TransformerFfn(d) => self.plan_ffn(d, x),
            Block::NestedBottleneck(d) if x == act::TRUNK => self.plan_nested(d),
            Block::NestedBottleneck(_) => false,
        }
    }

    /// The trunk tip and the policy and value heads. The tip goes to TMP; the heads work in H
    /// (p1), G (g1) and MID (v1); the policy is written through IN and the ownership through
    /// G. Metal Fused `planHeads`.
    fn plan_heads(&mut self, desc: &ModelDesc) -> Result<(), String> {
        let t = &desc.trunk;
        let ph = &desc.policy_head;
        let vh = &desc.value_head;
        let TrunkTip::BatchNorm(tip_bn) = &t.trunk_tip else {
            return Err("trunk tip is RMSNorm (not supported yet)".to_owned());
        };
        if [
            &ph.p1_conv,
            &ph.g1_conv,
            &ph.p2_conv,
            &vh.v1_conv,
            &vh.v_ownership_conv,
        ]
        .iter()
        .any(|c| !self.conv_supported(c))
        {
            return Err("unsupported conv shape in heads".to_owned());
        }
        if desc.num_value_channels != 3
            || vh.v3_mul.out_channels != 3
            || vh.v_ownership_conv.out_channels != 1
        {
            return Err("unexpected head output shape".to_owned());
        }
        if ph.gpool_to_bias_mul.in_channels != 3 * ph.g1_conv.out_channels {
            return Err("unexpected policy gpool shape".to_owned());
        }
        self.policy_c = us(ph.p2_conv.out_channels);
        self.num_score_c = us(vh.sv3_mul.out_channels);
        let pass_out = ph
            .gpool_to_pass_mul2
            .as_ref()
            .map_or(ph.gpool_to_pass_mul.out_channels, |m| m.out_channels);
        if us(pass_out) != self.policy_c || us(desc.num_score_value_channels) != self.num_score_c {
            return Err("unexpected pass/score output shape".to_owned());
        }
        self.step_bn_act(
            tip_bn,
            t.trunk_tip_activation.activation,
            act::TRUNK,
            act::TMP,
            false,
        );
        // policy
        self.step_conv(&ph.p1_conv, act::TMP, act::H, 0);
        self.step_conv(&ph.g1_conv, act::TMP, act::G, 0);
        self.step_bn_act(
            &ph.g1_bn,
            ph.g1_activation.activation,
            act::G,
            act::G,
            false,
        );
        self.step_pool(act::G, fb::POOL, us(ph.g1_conv.out_channels), false);
        self.step_mat_vec(
            &ph.gpool_to_bias_mul,
            None,
            Activation::Identity,
            fb::POOL,
            fb::GBIAS,
        );
        self.step_bn_act(&ph.p1_bn, ph.p1_activation.activation, act::H, act::H, true);
        self.step_conv(&ph.p2_conv, act::H, act::IN, 0);
        self.steps
            .push(Step::new(StepKind::Unpack, act::IN, 0, self.policy_c, 0));
        if let Some(mul2) = &ph.gpool_to_pass_mul2 {
            let pass_act = ph
                .pass_activation
                .as_ref()
                .map_or(Activation::Identity, |a| a.activation);
            self.step_mat_vec(
                &ph.gpool_to_pass_mul,
                ph.gpool_to_pass_bias.as_ref(),
                pass_act,
                fb::POOL,
                fb::PASSH,
            );
            self.step_mat_vec(mul2, None, Activation::Identity, fb::PASSH, fb::PASS);
        } else {
            self.step_mat_vec(
                &ph.gpool_to_pass_mul,
                None,
                Activation::Identity,
                fb::POOL,
                fb::PASS,
            );
        }
        // value
        self.step_conv(&vh.v1_conv, act::TMP, act::MID, 0);
        self.step_bn_act(
            &vh.v1_bn,
            vh.v1_activation.activation,
            act::MID,
            act::MID,
            false,
        );
        self.step_pool(act::MID, fb::VPOOL, us(vh.v1_conv.out_channels), true);
        self.step_mat_vec(
            &vh.v2_mul,
            Some(&vh.v2_bias),
            vh.v2_activation.activation,
            fb::VPOOL,
            fb::V2,
        );
        self.step_mat_vec(
            &vh.v3_mul,
            Some(&vh.v3_bias),
            Activation::Identity,
            fb::V2,
            fb::VALUE,
        );
        self.step_mat_vec(
            &vh.sv3_mul,
            Some(&vh.sv3_bias),
            Activation::Identity,
            fb::V2,
            fb::SCORE,
        );
        self.step_conv(&vh.v_ownership_conv, act::MID, act::G, 0);
        self.steps
            .push(Step::new(StepKind::Unpack, act::G, 1, 1, 0));
        Ok(())
    }

    /// Whether `s` runs by Winograd: a 3 × 3 with its `U`, padded input, and an epilogue of
    /// only the board bias, residual or BatchNorm. Metal Fused `isWinoStep`.
    pub(crate) fn is_wino_step(&self, s: &Step) -> bool {
        s.kind == StepKind::Conv
            && self.convs[s.idx].wino.is_some()
            && !s.compact
            && s.flags & !(epi::BOARD_BIAS | epi::RESIDUAL | epi::BNACT) == 0
    }

    /// Drops the direct weights of 3 × 3 convolutions that run only by Winograd, so that
    /// those weights are held once (DIFFERENCES.md).
    fn drop_unused_direct_weights(&mut self) {
        let mut direct = vec![false; self.convs.len()];
        for s in &self.steps {
            if s.kind == StepKind::Conv && !self.is_wino_step(s) {
                direct[s.idx] = true;
            }
        }
        for (ci, conv) in self.convs.iter_mut().enumerate() {
            if conv.wino.is_some()
                && !direct[ci]
                && let Some(w) = conv.w.take()
            {
                self.weights[w] = HostBuf::Half(Vec::new());
            }
        }
    }

    /// The activation buffer and row width a step reads, and those it writes.
    fn step_widths(&self, s: &Step) -> (Option<BufWidth>, Option<BufWidth>) {
        let a = |b: usize, w: usize| Some((b, w));
        match s.kind {
            StepKind::BnAct => {
                let ch = self.bns[s.idx].ch;
                (a(s.input, ch), a(s.out, ch))
            }
            StepKind::Conv => {
                let w = &self.convs[s.idx];
                let out = if s.flags & epi::SWIGLU != 0 {
                    w.cout / 2
                } else {
                    w.cout
                };
                (a(s.input, w.cin), a(s.out, out))
            }
            StepKind::Pool | StepKind::Unpack => (a(s.input, s.idx), None),
            StepKind::MatVec => (None, None),
            StepKind::RmsNorm => {
                let ch = self.rmss[s.idx].ch;
                (a(s.input, ch), a(s.out, ch))
            }
            StepKind::RowScale => (a(s.input, self.rmss[s.idx].ch), None),
            StepKind::Rope => (a(s.input, self.qkv_ld(&self.attns[s.idx])), None),
            StepKind::Attention => {
                let at = &self.attns[s.idx];
                (a(s.input, self.qkv_ld(at)), a(s.out, at.num_heads * at.vhd))
            }
            StepKind::SwiGlu => (a(s.input, 2 * s.idx), a(s.out, s.idx)),
        }
    }

    /// The row width of Q, K and V side by side.
    pub(crate) fn qkv_ld(&self, a: &AttnW) -> usize {
        (a.num_heads + a.num_kv_heads) * a.qhd + a.num_kv_heads * a.vhd
    }

    /// Sizes each buffer by the widest step that uses it (DIFFERENCES.md; Metal Fused makes
    /// every buffer as wide as the widest step of all).
    fn size_buffers(&mut self) {
        let mut act_width = [0; act::COUNT];
        act_width[act::IN] = self.in_ld;
        let mut float_width = [1; fb::COUNT];
        float_width[fb::GBIAS] = self.trunk_c;
        for s in &self.steps {
            let (r, w) = self.step_widths(s);
            for (b, width) in r.into_iter().chain(w) {
                act_width[b] = act_width[b].max(width);
            }
            match s.kind {
                StepKind::Pool => float_width[s.out] = float_width[s.out].max(3 * s.idx),
                StepKind::MatVec => {
                    let m = &self.mats[s.idx];
                    float_width[s.input] = float_width[s.input].max(m.in_c);
                    float_width[s.out] = float_width[s.out].max(m.out_c);
                }
                _ => {}
            }
        }
        self.act_width = act_width;
        self.float_width = float_width;
    }

    /// Bytes of the weights on the GPU.
    pub(crate) fn weight_bytes(&self) -> usize {
        self.weights.iter().map(HostBuf::bytes).sum()
    }

    /// Fills `out` (`[B][trunkC]`) with each board's bias from the global inputs:
    /// `initialMatMul(global) [+ sgfMetadataEncoder(meta)]`. Metal Fused `computeGlobalBias`.
    pub(crate) fn global_bias(
        &self,
        global: &[f32],
        meta: Option<&[f32]>,
        b: usize,
        out: &mut [f32],
    ) {
        let g = &self.global;
        let (ng, nm, tc) = (self.num_global, self.num_meta, self.trunk_c);
        for i in 0..b {
            let o = &mut out[i * tc..(i + 1) * tc];
            mat_vec(&g.initial, &global[i * ng..(i + 1) * ng], o, false);
            if let (Some(e), Some(meta)) = (&g.meta, meta) {
                let mut h1 = vec![0.0; us(e.mul1.out_channels)];
                let mut h2 = vec![0.0; us(e.mul2.out_channels)];
                mat_vec(&e.mul1, &meta[i * nm..(i + 1) * nm], &mut h1, false);
                for (v, b) in h1.iter_mut().zip(&e.bias1.weights) {
                    *v = activate(*v + b, act_id(e.act1.activation));
                }
                mat_vec(&e.mul2, &h1, &mut h2, false);
                for (v, b) in h2.iter_mut().zip(&e.bias2.weights) {
                    *v = activate(*v + b, act_id(e.act2.activation));
                }
                mat_vec(&e.mul3, &h2, o, true);
            }
        }
    }
}

/// `out[o] (+)= Σ_i in[i] W[i][o]`. Metal Fused `matVec`.
fn mat_vec(m: &MatMulLayerDesc, input: &[f32], out: &mut [f32], accumulate: bool) {
    let (ni, no) = (us(m.in_channels), us(m.out_channels));
    for (o, out) in out.iter_mut().enumerate().take(no) {
        let mut s = 0.0;
        for (i, x) in input.iter().enumerate().take(ni) {
            s += x * m.weights[i * no + o];
        }
        *out = if accumulate { *out + s } else { s };
    }
}

/// KataGo's activations by number, as `mf_activate` and Metal Fused `activate`.
pub(crate) fn activate(x: f32, act: i32) -> f32 {
    let mish = |y: f32| if y > 20.0 { y } else { y.exp().ln_1p() };
    match act {
        1 => x.max(0.0),
        2 => x * mish(x).tanh(),
        3 => x / (1.0 + (-x).exp()),
        12 => x * mish(8.0 * x).tanh(),
        _ => x,
    }
}

/// What a GPU with these caps runs everything on, for tests and logs.
#[cfg(test)]
pub(crate) fn caps_of(tensorops: bool, neural: bool) -> u32 {
    let mut caps = cap::SIMDGROUP_MATRIX;
    if tensorops {
        caps |= cap::TENSOROPS;
    }
    if neural {
        caps |= cap::NEURAL_ACCELERATOR;
    }
    caps
}
