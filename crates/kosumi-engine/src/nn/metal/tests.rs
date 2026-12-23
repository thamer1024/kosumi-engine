//! Metal Fused's plans run on the CPU emulator of its kernels, against the CPU net. The
//! values differ by fp16's rounding, as on the GPU; the tolerance is the wgpu backend's in
//! fp16.

use super::emu::Emu;
use super::plan::{Options, caps_of};
use super::{build_program, in_chunks};
use crate::nn::backend::NetInput;
use crate::nn::compute::{Network, WeightPrecision};
use crate::nn::desc::{Block, ModelDesc};

/// `reference/model`, or `KOSUMI_MODEL_DIR` where that is missing.
fn model_dir() -> std::path::PathBuf {
    std::env::var_os("KOSUMI_MODEL_DIR").map_or_else(
        || std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../reference/model"),
        std::path::PathBuf::from,
    )
}

/// The largest difference from the CPU allowed, relative to values above 1: fp16 loses about
/// 5e-4 at each layer (as `gpu::net`'s fp16 tolerance).
const TOLERANCE: f32 = 5e-2;

/// Inputs for boards of `sizes` in a 19 × 19 net: made-up stones, global and metadata inputs.
pub(super) fn inputs(sizes: &[usize], meta: usize) -> (Vec<f32>, Vec<f32>, Vec<f32>) {
    let (n, c) = (19, 22);
    let mut spatial = vec![0.0; sizes.len() * n * n * c];
    for (b, &size) in sizes.iter().enumerate() {
        for y in 0..size {
            for x in 0..size {
                let base = ((b * n + y) * n + x) * c;
                spatial[base] = 1.0;
                for ch in 1..c {
                    if (x * 3 + y * 5 + ch * 7 + b) % 4 == 0 {
                        spatial[base + ch] = 1.0;
                    }
                }
            }
        }
    }
    let global = (0..sizes.len() * 19)
        .map(|i| if i % 5 == 0 { 0.5 } else { 0.0 })
        .collect();
    let meta = (0..sizes.len() * meta)
        .map(|i| if i % 7 == 0 { 1.0 } else { 0.0 })
        .collect();
    (spatial, global, meta)
}

/// A path through the kernels.
struct Path {
    name: &'static str,
    caps: u32,
    opts: Options,
}

fn simdgroup() -> Path {
    Path {
        name: "simdgroup (M1-M4)",
        caps: caps_of(false, false),
        opts: Options::default(),
    }
}

fn tensorops() -> Path {
    Path {
        name: "tensorops (M5)",
        caps: caps_of(true, true),
        opts: Options::default(),
    }
}

fn unfused() -> Path {
    Path {
        name: "simdgroup, no fusion, no compact, no Winograd, no small tiles",
        caps: caps_of(false, false),
        opts: Options {
            fuse: false,
            compact: false,
            wino: false,
            small: false,
            ..Options::default()
        },
    }
}

/// Blocks enough for every kind that the models of nested blocks repeat.
const SHALLOW_BLOCKS: usize = 3;

/// Cuts the trunk of a large model, whose blocks repeat, so that its test takes seconds.
pub(super) fn cut_to_shallow(desc: &mut ModelDesc) {
    let kinds = |blocks: &[Block]| {
        let mut kinds: Vec<_> = blocks
            .iter()
            .map(|b| match b {
                Block::NestedBottleneck(nb) => {
                    nb.blocks.iter().map(std::mem::discriminant).collect()
                }
                _ => vec![std::mem::discriminant(b)],
            })
            .collect::<Vec<_>>()
            .concat();
        kinds.dedup();
        kinds
    };
    let all = kinds(&desc.trunk.blocks);
    desc.trunk.blocks.truncate(SHALLOW_BLOCKS);
    let kept = kinds(&desc.trunk.blocks);
    assert!(all.iter().all(|k| kept.contains(k)), "a kind was cut off");
}

fn compare(model: &str, meta_channels: usize, paths: &[Path], batches: &[&[usize]]) {
    let mut desc = ModelDesc::load(&model_dir().join(model)).unwrap();
    if desc.trunk.trunk_num_channels > 128 {
        cut_to_shallow(&mut desc);
    }
    let cpu = Network::new(&desc, WeightPrecision::F32).unwrap();
    for path in paths {
        let prog = build_program(&desc, (19, 19), (path.caps, 10), &path.opts, &|_| true)
            .unwrap_or_else(|e| panic!("{model} on {}: {e}", path.name));
        for sizes in batches {
            let (spatial, global, meta) = inputs(sizes, meta_channels);
            let input = NetInput {
                batch: sizes.len(),
                x_len: 19,
                y_len: 19,
                spatial: &spatial,
                global: &global,
                meta: (meta_channels > 0).then_some(meta.as_slice()),
            };
            let want = cpu.apply(&input);
            // Batches of two at most, as a scratch set smaller than the batch would be split.
            let mut emu = Emu::new(&prog, 2);
            let got = in_chunks(&input, 2, |part| prog.apply_on(&mut emu, part)).unwrap();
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
                eprintln!("{model} {} {sizes:?} {name}: {worst:e}", path.name);
                assert!(
                    worst < TOLERANCE,
                    "{model} {} {sizes:?} {name}: {worst}",
                    path.name
                );
            }
        }
    }
}

#[test]
fn b10c128_plans_match_the_cpu() {
    compare(
        "kata1-b10c128-s1141046784-d204142634.txt.gz",
        0,
        &[simdgroup(), tensorops(), unfused()],
        &[&[19], &[9, 19, 13]],
    );
}

#[test]
fn human_model_plans_match_the_cpu() {
    compare(
        "b18c384nbt-humanv0.bin.gz",
        192,
        &[simdgroup(), tensorops()],
        &[&[19, 13]],
    );
}

#[test]
fn transformer_plans_match_the_cpu() {
    compare(
        "kata1-tf3-b11c768-s11003M-d5973M-7gres.bin.gz",
        0,
        &[simdgroup(), tensorops(), unfused()],
        &[&[19, 9]],
    );
}

#[test]
fn weights_run_by_winograd_are_held_once() {
    let desc =
        ModelDesc::load(&model_dir().join("kata1-b10c128-s1141046784-d204142634.txt.gz")).unwrap();
    let with = build_program(
        &desc,
        (19, 19),
        (caps_of(false, false), 10),
        &Options::default(),
        &|_| true,
    )
    .unwrap();
    let opts = Options {
        wino: false,
        ..Options::default()
    };
    let without = build_program(&desc, (19, 19), (caps_of(false, false), 10), &opts, &|_| {
        true
    })
    .unwrap();
    // U is 16/9 of a 3 × 3's weights; nearly every weight is in a 3 × 3.
    let ratio = with.weight_bytes() as f64 / without.weight_bytes() as f64;
    assert!(ratio < 16.0 / 9.0 + 0.05, "{ratio}");
    assert!(with.convs.iter().any(|c| c.wino.is_some() && c.w.is_none()));
}

#[test]
fn buffers_are_as_wide_as_their_widest_step() {
    let desc = ModelDesc::load(&model_dir().join("kata1-tf3-b11c768-s11003M-d5973M-7gres.bin.gz"))
        .unwrap();
    let prog = build_program(
        &desc,
        (19, 19),
        (caps_of(false, false), 10),
        &Options::default(),
        &|_| true,
    )
    .unwrap();
    let widest = *prog.act_width.iter().max().unwrap();
    let all_widest = prog.act_width.len() * widest;
    let used: usize = prog.act_width.iter().sum();
    eprintln!(
        "tf3 act widths {:?}, scratch for 8 boards {} MB",
        prog.act_width,
        prog.scratch_bytes(8) >> 20
    );
    assert!(used < all_widest, "{:?}", prog.act_width);
}

#[test]
fn a_model_it_cannot_plan_is_refused() {
    let mut desc =
        ModelDesc::load(&model_dir().join("kata1-b10c128-s1141046784-d204142634.txt.gz")).unwrap();
    desc.trunk.initial_conv.dilation_x = 2;
    let err = build_program(
        &desc,
        (19, 19),
        (caps_of(false, false), 10),
        &Options::default(),
        &|_| true,
    )
    .unwrap_err();
    assert!(err.contains("initial conv"), "{err}");
    let err = build_program(&desc, (19, 19), (0, 10), &Options::default(), &|_| true).unwrap_err();
    assert!(err.contains("no usable kernel"), "{err}");
}

/// Off Apple's systems the Metal backend is wgpu, and says why.
#[cfg(not(target_vendor = "apple"))]
#[test]
fn off_apple_metal_falls_back_to_wgpu() {
    use crate::nn::backend::BackendKind;
    use crate::nn::eval::NNEvaluator;
    let desc =
        ModelDesc::load(&model_dir().join("kata1-b10c128-s1141046784-d204142634.txt.gz")).unwrap();
    for fp16 in [WeightPrecision::F16, WeightPrecision::F32] {
        match NNEvaluator::new(&desc, 19, 19, BackendKind::Metal, fp16) {
            Ok(e) => {
                assert_eq!(e.backend_name(), "wgpu");
                let why = if fp16 == WeightPrecision::F16 {
                    "Metal is only on Apple's systems"
                } else {
                    "useFP16 = false"
                };
                assert!(e.device().contains(why), "{}", e.device());
            }
            Err(e) => eprintln!("no wgpu GPU, not checked: {e}"),
        }
    }
}

#[test]
fn katagos_net_runs_on_the_gpu_by_default() {
    use super::autoselect::Choice;
    assert_eq!(super::default_choice(), Choice::Stock);
}

#[test]
fn the_neural_engine_runs_by_default_only_a_convolutional_net_compiled_for_it() {
    use super::prefers_neural_engine;
    assert!(prefers_neural_engine(false, true));
    // A transformer stays on the GPU even when compiled for Core ML.
    assert!(!prefers_neural_engine(true, true));
    assert!(!prefers_neural_engine(false, false));
    assert!(!prefers_neural_engine(true, false));
}

#[test]
fn metal_use_fused_stands_for_mf_engine_on_and_off() {
    use super::fused_mode;
    assert_eq!(fused_mode(Some(true)), "on");
    assert_eq!(fused_mode(Some(false)), "off");
    assert_eq!(fused_mode(None), "");
}
