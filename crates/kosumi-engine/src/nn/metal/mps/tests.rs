//! KataGo's MPSGraph net, computed on the CPU, against the CPU net. With its trunk in f32, they
//! differ only by the order of the sums; in f16, by the rounding of each operation's result,
//! which also shows an overflow.

use std::rc::Rc;

use super::cpu::{Cpu, Nd};
use super::tokens::supports;
use super::{Float, build, policy_to_nhwc, to_nchw};
use crate::nn::backend::{NetInput, NetOutput};
use crate::nn::compute::{Network, WeightPrecision};
use crate::nn::desc::{
    Activation, Block, ModelDesc, Rope, TransformerAttentionDesc, TransformerFfnDesc,
};
use crate::nn::metal::tests::{cut_to_shallow, inputs};

/// `reference/model`, or `KOSUMI_MODEL_DIR` where that is missing.
fn model_dir() -> std::path::PathBuf {
    std::env::var_os("KOSUMI_MODEL_DIR").map_or_else(
        || std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../reference/model"),
        std::path::PathBuf::from,
    )
}

fn load(model: &str) -> ModelDesc {
    ModelDesc::load(&model_dir().join(model)).unwrap()
}

/// As [`tolerance`], with the trunk in f16.
const F16_TOLERANCE: f32 = 0.05;

/// The largest difference from the CPU net allowed, relative to values above 1.
fn tolerance(float: Float) -> f32 {
    match float {
        Float::F32 => 1e-3,
        Float::F16 => F16_TOLERANCE,
    }
}

/// A made-up batch of boards of `sizes`, in a 19 × 19 net.
struct Batch {
    rows: usize,
    spatial: Vec<f32>,
    global: Vec<f32>,
    meta: Vec<f32>,
}

impl Batch {
    fn new(sizes: &[usize], meta_channels: usize) -> Self {
        let (spatial, global, meta) = inputs(sizes, meta_channels);
        Self {
            rows: sizes.len(),
            spatial,
            global,
            meta,
        }
    }

    fn input(&self) -> NetInput<'_> {
        NetInput {
            batch: self.rows,
            x_len: 19,
            y_len: 19,
            spatial: &self.spatial,
            global: &self.global,
            meta: (!self.meta.is_empty()).then_some(self.meta.as_slice()),
        }
    }

    /// The outputs of the graph of `desc`.
    fn run(&self, desc: &ModelDesc, float: Float) -> NetOutput {
        self.run_built(desc, float, false)
    }

    /// The outputs of the graph of `desc`, built without the mask's work if `exact`.
    fn run_built(&self, desc: &ModelDesc, float: Float, exact: bool) -> NetOutput {
        let (b, hw) = (self.rows, 19 * 19);
        let (c, g) = (
            desc.num_input_channels as usize,
            desc.num_input_global_channels as usize,
        );
        let (nchw, mask) = to_nchw(&self.spatial, b, c, hw);
        let nd = |shape: Vec<usize>, data: Vec<f32>| {
            let float = Float::F32;
            Rc::new(Nd { shape, data, float })
        };
        let meta_channels = self.meta.len() / b;
        let mut ops = Cpu {
            spatial: nd(vec![b, c, 19, 19], nchw),
            global: nd(vec![b, g, 1, 1], self.global.clone()),
            meta: (meta_channels > 0).then(|| nd(vec![b, meta_channels, 1, 1], self.meta.clone())),
            mask: nd(vec![b, 1, 19, 19], mask),
            ran: Vec::new(),
        };
        let out = build(&mut ops, desc, 19, 19, float, exact).unwrap();
        check_types(&ops.ran, float);
        let pc = desc.num_policy_channels as usize;
        assert_eq!(out.policy.shape, [b, pc, 19, 19]);
        assert_eq!(out.pass.shape, [b, pc]);
        assert_eq!(out.value.shape, [b, 3]);
        assert_eq!(out.ownership.shape, [b, 1, 19, 19]);
        // The heads are in f32 whatever the trunk is in.
        assert_eq!(out.policy.float, Float::F32);
        NetOutput {
            policy: policy_to_nhwc(&out.policy.data, b, pc, hw),
            policy_pass: out.pass.data.clone(),
            value: out.value.data.clone(),
            score_value: out.score.data.clone(),
            ownership: out.ownership.data.clone(),
        }
    }
}

/// Checks that the trunk ran in `trunk`, but for its sums over the board or the channels and Mish,
/// which like the heads run in f32.
fn check_types(ran: &[(&str, Float)], trunk: Float) {
    let count = |name: &str, float| ran.iter().filter(|&&r| r == (name, float)).count();
    // The convolutions of the heads: 3 of the policy's and 2 of the value's.
    assert_eq!(count("conv", Float::F32).min(5), 5);
    if trunk == Float::F16 {
        assert_eq!(count("conv", Float::F32), 5);
        assert!(count("conv", Float::F16) > 0);
        assert!(count("matmul", Float::F16) > 0);
        assert_eq!(count("softmax", Float::F32), 0);
    }
    assert_eq!(count("reduce", Float::F16), 0);
    assert_eq!(count("tanh", Float::F16), 0);
}

/// Compares the graph with the CPU net on a batch of boards of `sizes`.
fn compare(desc: &ModelDesc, meta_channels: usize, sizes: &[usize], floats: &[Float]) {
    let batch = Batch::new(sizes, meta_channels);
    let want = Network::new(desc, WeightPrecision::F32)
        .unwrap()
        .apply(&batch.input());
    for &float in floats {
        let got = batch.run(desc, float);
        for (name, w, g) in [
            ("policy", &want.policy, &got.policy),
            ("pass", &want.policy_pass, &got.policy_pass),
            ("value", &want.value, &got.value),
            ("score", &want.score_value, &got.score_value),
            ("ownership", &want.ownership, &got.ownership),
        ] {
            assert_eq!(w.len(), g.len(), "{name}");
            assert!(g.iter().all(|v| v.is_finite()), "{float:?} {name}");
            let worst = w
                .iter()
                .zip(g)
                .map(|(a, b)| (a - b).abs() / a.abs().max(1.0))
                .fold(0.0f32, f32::max);
            let what = format!("{} {sizes:?} {float:?} {name}: {worst:e}", desc.name);
            eprintln!("{what}");
            assert!(worst < tolerance(float), "{what}");
        }
    }
}

const BOTH: [Float; 2] = [Float::F32, Float::F16];

/// The graph without the mask's work (`optimizeIdentityMask`) must give full boards what the
/// graph with the mask gives them: in f32 they differ only by the mask's sums, computed there
/// and constants here.
fn exact_matches_masked(desc: &ModelDesc, meta_channels: usize) {
    let batch = Batch::new(&[19, 19], meta_channels);
    for float in BOTH {
        let masked = batch.run_built(desc, float, false);
        let exact = batch.run_built(desc, float, true);
        for (name, m, e) in [
            ("policy", &masked.policy, &exact.policy),
            ("pass", &masked.policy_pass, &exact.policy_pass),
            ("value", &masked.value, &exact.value),
            ("score", &masked.score_value, &exact.score_value),
            ("ownership", &masked.ownership, &exact.ownership),
        ] {
            let worst = m
                .iter()
                .zip(e)
                .map(|(a, b)| (a - b).abs() / a.abs().max(1.0))
                .fold(0.0f32, f32::max);
            let what = format!("{} exact {float:?} {name}: {worst:e}", desc.name);
            eprintln!("{what}");
            assert!(worst < tolerance(float), "{what}");
        }
    }
}

#[test]
fn graphs_without_the_mask_match_those_with_it_on_full_boards() {
    exact_matches_masked(&load("kata1-b10c128-s1141046784-d204142634.txt.gz"), 0);
    let mut tf = load("kata1-tf3-b11c768-s11003M-d5973M-7gres.bin.gz");
    cut_to_shallow(&mut tf);
    exact_matches_masked(&tf, 0);
}

#[test]
fn a_board_that_does_not_fill_the_net_is_refused_without_the_mask() {
    assert!(super::check_full_boards(&[1.0, 1.0]).is_ok());
    assert!(super::check_full_boards(&[1.0, 0.0]).is_err());
}

#[test]
fn b10c128_graph_matches_the_cpu() {
    let desc = load("kata1-b10c128-s1141046784-d204142634.txt.gz");
    compare(&desc, 0, &[19], &BOTH);
    compare(&desc, 0, &[9, 19, 13], &BOTH);
}

#[test]
fn human_model_graph_matches_the_cpu() {
    let mut desc = load("b18c384nbt-humanv0.bin.gz");
    cut_to_shallow(&mut desc);
    compare(&desc, 192, &[19, 13], &BOTH);
}

#[test]
fn transformer_graph_matches_the_cpu() {
    let mut desc = load("kata1-tf3-b11c768-s11003M-d5973M-7gres.bin.gz");
    cut_to_shallow(&mut desc);
    compare(&desc, 0, &[19, 9], &BOTH);
}

/// The attention block with its KV heads halved, each for two query heads.
fn halve_kv_heads(d: &mut TransformerAttentionDesc) {
    let kv = d.num_kv_heads / 2;
    for (proj, dim) in [(&mut d.k_proj, d.q_head_dim), (&mut d.v_proj, d.v_head_dim)] {
        let (old, new) = (proj.out_channels as usize, (kv * dim) as usize);
        proj.weights = proj
            .weights
            .chunks(old)
            .flat_map(|row| row[..new].iter().copied())
            .collect();
        proj.out_channels = kv * dim;
    }
    d.num_kv_heads = kv;
    if let Rope::Learnable(freqs) = &mut d.rope {
        freqs.truncate(freqs.len() / 2);
    }
}

/// KV heads shared by query heads, whose frequencies those take, and then RoPE's fixed
/// frequencies: forms that the model itself may not have.
#[test]
fn grouped_heads_and_both_kinds_of_frequencies_match_the_cpu() {
    let mut desc = load("kata1-tf3-b11c768-s11003M-d5973M-7gres.bin.gz");
    desc.trunk.blocks.truncate(1);
    let d = first_attention(&mut desc.trunk.blocks).unwrap();
    halve_kv_heads(d);
    assert!(d.num_heads > d.num_kv_heads && d.num_kv_heads > 1);
    assert!(matches!(d.rope, Rope::Learnable(_)));
    compare(&desc, 0, &[9], &BOTH);
    first_attention(&mut desc.trunk.blocks).unwrap().rope = Rope::Fixed(100.0);
    compare(&desc, 0, &[9], &[Float::F32]);
}

/// Transformer blocks inside a block in NCHW, after a block that is token-major throughout: each
/// run changes layout at its ends.
#[test]
fn transformer_blocks_between_others_match_the_cpu() {
    let mut desc = load("kata1-tf3-b11c768-s11003M-d5973M-7gres.bin.gz");
    desc.trunk.blocks.truncate(2);
    // A 3×3 convolution, the 1×1 one within zeros, keeps the second block in NCHW outside.
    let Block::NestedBottleneck(nested) = &mut desc.trunk.blocks[1] else {
        panic!("not a nested block");
    };
    let conv = &mut nested.pre_conv;
    assert_eq!((conv.conv_x_size, conv.conv_y_size), (1, 1));
    conv.weights = conv
        .weights
        .iter()
        .flat_map(|&w| [0.0, 0.0, 0.0, 0.0, w, 0.0, 0.0, 0.0, 0.0])
        .collect();
    (conv.conv_x_size, conv.conv_y_size) = (3, 3);
    assert!(supports(&desc.trunk.blocks[0]) && !supports(&desc.trunk.blocks[1]));
    compare(&desc, 0, &[9], &BOTH);
}

fn first_attention(blocks: &mut [Block]) -> Option<&mut TransformerAttentionDesc> {
    blocks.iter_mut().find_map(|b| match b {
        Block::TransformerAttention(a) => Some(&mut **a),
        Block::NestedBottleneck(nb) => first_attention(&mut nb.blocks),
        _ => None,
    })
}

/// A small graph that is never computed: what `build` refuses.
fn refuses(desc: &ModelDesc) -> String {
    let nd = |shape: Vec<usize>| {
        let n = shape.iter().product();
        Rc::new(Nd {
            shape,
            data: vec![0.0; n],
            float: Float::F32,
        })
    };
    let c = desc.num_input_channels as usize;
    let g = desc.num_input_global_channels as usize;
    let mut ops = Cpu {
        spatial: nd(vec![1, c, 2, 2]),
        global: nd(vec![1, g, 1, 1]),
        meta: None,
        mask: nd(vec![1, 1, 2, 2]),
        ran: Vec::new(),
    };
    match build(&mut ops, desc, 2, 2, Float::F16, false) {
        Ok(_) => panic!("built"),
        Err(e) => e,
    }
}

#[test]
fn what_katagos_metal_backend_refuses_is_refused() {
    let desc = load("kata1-b10c128-s1141046784-d204142634.txt.gz");
    let mut scale8 = desc.clone();
    scale8.trunk.trunk_tip_activation.activation = Activation::MishScale8;
    assert!(refuses(&scale8).contains("MISH_SCALE8"));
    let mut dilated = desc;
    dilated.trunk.initial_conv.dilation_x = 2;
    assert!(refuses(&dilated).contains("dilated"));
    let mut tf = load("kata1-tf3-b11c768-s11003M-d5973M-7gres.bin.gz");
    first_ffn(&mut tf.trunk.blocks).unwrap().linear_gate = None;
    assert!(refuses(&tf).contains("non-SwiGLU"));
}

fn first_ffn(blocks: &mut [Block]) -> Option<&mut TransformerFfnDesc> {
    blocks.iter_mut().find_map(|b| match b {
        Block::TransformerFfn(f) => Some(&mut **f),
        Block::NestedBottleneck(nb) => first_ffn(&mut nb.blocks),
        _ => None,
    })
}
