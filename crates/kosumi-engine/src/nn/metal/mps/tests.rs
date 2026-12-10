//! KataGo's MPSGraph net, computed on the CPU, against the CPU net. Both are f32, so they
//! differ only by the order of the sums.

use std::rc::Rc;

use super::cpu::{Cpu, Nd};
use super::{build, policy_to_nhwc, to_nchw};
use crate::nn::backend::{Backend, NetInput};
use crate::nn::compute::{Network, WeightPrecision};
use crate::nn::desc::{Activation, Block, ModelDesc, TransformerFfnDesc};
use crate::nn::metal::tests::inputs;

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

/// The largest difference from the CPU net allowed, relative to values above 1.
const TOLERANCE: f32 = 1e-3;

fn compare(model: &str, meta_channels: usize, batches: &[&[usize]]) {
    let desc = load(model);
    let cpu_net = Network::new(&desc, WeightPrecision::F32).unwrap();
    let (c, g, hw) = (
        desc.num_input_channels as usize,
        desc.num_input_global_channels as usize,
        19 * 19,
    );
    for sizes in batches {
        let b = sizes.len();
        let (spatial, global, meta) = inputs(sizes, meta_channels);
        let input = NetInput {
            batch: b,
            x_len: 19,
            y_len: 19,
            spatial: &spatial,
            global: &global,
            meta: (meta_channels > 0).then_some(meta.as_slice()),
        };
        let want = Backend::apply(&cpu_net, &input).unwrap();
        let (nchw, mask) = to_nchw(&spatial, b, c, hw);
        let nd = |shape: Vec<usize>, data: Vec<f32>| Rc::new(Nd { shape, data });
        let mut ops = Cpu {
            spatial: nd(vec![b, c, 19, 19], nchw),
            global: nd(vec![b, g, 1, 1], global.clone()),
            meta: (meta_channels > 0).then(|| nd(vec![b, meta_channels, 1, 1], meta.clone())),
            mask: nd(vec![b, 1, 19, 19], mask),
        };
        let out = build(&mut ops, &desc, 19, 19).unwrap();
        let pc = desc.num_policy_channels as usize;
        assert_eq!(out.policy.shape, [b, pc, 19, 19]);
        assert_eq!(out.pass.shape, [b, pc]);
        assert_eq!(out.value.shape, [b, 3]);
        assert_eq!(out.ownership.shape, [b, 1, 19, 19]);
        let policy = policy_to_nhwc(&out.policy.data, b, pc, hw);
        for (name, w, g) in [
            ("policy", &want.policy, &policy),
            ("pass", &want.policy_pass, &out.pass.data),
            ("value", &want.value, &out.value.data),
            ("score", &want.score_value, &out.score.data),
            ("ownership", &want.ownership, &out.ownership.data),
        ] {
            assert_eq!(w.len(), g.len(), "{name}");
            let worst = w
                .iter()
                .zip(g)
                .map(|(a, b)| (a - b).abs() / a.abs().max(1.0))
                .fold(0.0f32, f32::max);
            eprintln!("{model} {sizes:?} {name}: {worst:e}");
            assert!(worst < TOLERANCE, "{model} {sizes:?} {name}: {worst}");
        }
    }
}

#[test]
fn b10c128_graph_matches_the_cpu() {
    compare(
        "kata1-b10c128-s1141046784-d204142634.txt.gz",
        0,
        &[&[19], &[9, 19, 13]],
    );
}

#[test]
fn human_model_graph_matches_the_cpu() {
    compare("b18c384nbt-humanv0.bin.gz", 192, &[&[19, 13]]);
}

#[test]
fn transformer_graph_matches_the_cpu() {
    compare(
        "kata1-tf3-b11c768-s11003M-d5973M-7gres.bin.gz",
        0,
        &[&[19, 9]],
    );
}

/// A small graph that is never computed: what `build` refuses.
fn refuses(desc: &ModelDesc) -> String {
    let nd = |shape: Vec<usize>| {
        let n = shape.iter().product();
        Rc::new(Nd {
            shape,
            data: vec![0.0; n],
        })
    };
    let c = desc.num_input_channels as usize;
    let g = desc.num_input_global_channels as usize;
    let mut ops = Cpu {
        spatial: nd(vec![1, c, 2, 2]),
        global: nd(vec![1, g, 1, 1]),
        meta: None,
        mask: nd(vec![1, 1, 2, 2]),
    };
    match build(&mut ops, desc, 2, 2) {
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
