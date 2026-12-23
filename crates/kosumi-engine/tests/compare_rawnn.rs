//! Compares one evaluation of the b10c128 model and the human model with KataGo 1.19.0's GTP
//! `kata-raw-nn` and `kata-raw-human-nn` (Eigen backend, net size 19), saved by `tools/capture-rawnn.py` for the positions of
//! `tests/data/rawnn/positions.txt`.
//!
//! The comparison is [`selfcheck::compare_positions`], which a test app calls on devices where
//! tests cannot run; its tolerances are those of `DIFFERENCES.md`.

use std::path::{Path, PathBuf};

use kosumi_engine::nn::eval::{NNEvaluator, WeightPrecision};
use kosumi_engine::nn::sgfmetadata::SgfMetadata;
use kosumi_engine::selfcheck::{self, NN_LEN};

fn root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// Evaluates every `every`-th position of `positions.txt` and compares with `expected_file`.
fn compare_model(model_file: &str, expected_file: &str, meta: Option<&SgfMetadata>, every: usize) {
    compare_model_in(
        model_file,
        expected_file,
        meta,
        every,
        WeightPrecision::F32,
        1.0,
    );
}

/// [`compare_model`] with the weights held in `precision`, within the tolerances times
/// `slack`.
fn compare_model_in(
    model_file: &str,
    expected_file: &str,
    meta: Option<&SgfMetadata>,
    every: usize,
    precision: WeightPrecision,
    slack: f32,
) {
    let eval = NNEvaluator::load_with_precision(
        &root().join("reference/model").join(model_file),
        NN_LEN,
        NN_LEN,
        precision,
    )
    .unwrap();
    let label = format!("{model_file} {precision:?}");
    compare_eval(&eval, &label, expected_file, meta, every, slack);
}

/// Evaluates every `every`-th position on `eval` and compares with `expected_file`, within the
/// tolerances times `slack`.
fn compare_eval(
    eval: &NNEvaluator,
    label: &str,
    expected_file: &str,
    meta: Option<&SgfMetadata>,
    every: usize,
    slack: f32,
) {
    let root = root();
    let data = root.join("tests/data/rawnn");
    let positions = std::fs::read_to_string(data.join("positions.txt")).unwrap();
    let expected = std::fs::read_to_string(data.join(expected_file)).unwrap();
    let d = selfcheck::compare_positions(eval, &positions, &expected, meta, every, slack)
        .unwrap_or_else(|e| panic!("{label}: {e}"));
    eprintln!(
        "{label}: largest differences: policy {:e}, values {:e}, ownership {:e}",
        d.policy, d.values, d.ownership
    );
}

#[test]
fn b10c128_matches_kata_raw_nn() {
    compare_model(
        "kata1-b10c128-s1141046784-d204142634.txt.gz",
        "b10c128.katago.jsonl",
        None,
        1,
    );
}

/// The human model with `humanSLProfile` `rank_5k`, against `kata-raw-human-nn`. Every 4th
/// position only, since the 384-channel model takes about half a second per position in a
/// debug build; all 82 positions match too.
#[test]
fn human_model_matches_kata_raw_human_nn() {
    let meta = SgfMetadata::profile("rank_5k").unwrap();
    compare_model(
        "b18c384nbt-humanv0.bin.gz",
        "humanv0-rank_5k.katago.jsonl",
        Some(&meta),
        4,
    );
}

/// The transformer model (attention with learned RoPE, SwiGLU feed-forward blocks), against
/// `kata-raw-nn`. Every 4th position only, as for the human model; all 82 positions match
/// too.
#[test]
fn transformer_model_matches_kata_raw_nn() {
    compare_model(
        "kata1-tf3-b11c768-s11003M-d5973M-7gres.bin.gz",
        "tf3-b11c768.katago.jsonl",
        None,
        4,
    );
}

/// The three models with their weights held in fp16: how far they are from KataGo's
/// 32-bit outputs. The slack is about twice the largest difference
/// measured: b10c128 policy 1.2e-3, values 2.5e-2 relative; the human model and tf3 policy
/// 1.4e-4 and 4.6e-4, values 6.4e-3 and 4.5e-3.
#[test]
fn fp16_weights_stay_close_to_kata_raw_nn() {
    compare_model_in(
        "kata1-b10c128-s1141046784-d204142634.txt.gz",
        "b10c128.katago.jsonl",
        None,
        1,
        WeightPrecision::F16,
        50.0,
    );
    let meta = SgfMetadata::profile("rank_5k").unwrap();
    compare_model_in(
        "b18c384nbt-humanv0.bin.gz",
        "humanv0-rank_5k.katago.jsonl",
        Some(&meta),
        4,
        WeightPrecision::F16,
        15.0,
    );
    compare_model_in(
        "kata1-tf3-b11c768-s11003M-d5973M-7gres.bin.gz",
        "tf3-b11c768.katago.jsonl",
        None,
        4,
        WeightPrecision::F16,
        15.0,
    );
}

/// The three models on TensorRT (`tensorrt` feature, an NVIDIA GPU), in f32 and fp16. The
/// slack is about twice the largest difference measured on an RTX 4070 Ti.
/// f32 is further than the CPU, since TensorRT may compute f32 in TF32 where the GPU has it, as
/// KataGo's TensorRT backend leaves it to: on Linux (TensorRT 10.16) only tf3's matrix products
/// (policy 8.6e-4, values 7.4e-3 relative), on Windows the human model's convolutions too
/// (values 1.5e-3). With `KOSUMI_TRT_NO_TF32=1` all three match as the CPU does. fp16 keeps the activations in 16 bits too, so it is
/// further than the fp16 weights above: b10c128 policy 4.9e-3, values 7.1e-2; the human model
/// 5.5e-3 and 1.0e-1; tf3 4.6e-3 and 1.3e-2. The engines are built at the start, from a timing
/// cache in `build/trt-home` after the first run.
#[cfg(feature = "tensorrt")]
#[test]
fn tensorrt_matches_kata_raw_nn() {
    use kosumi_engine::nn::trt::TrtSettings;
    let human = SgfMetadata::profile("rank_5k").unwrap();
    let cases = [
        (
            "kata1-b10c128-s1141046784-d204142634.txt.gz",
            "b10c128.katago.jsonl",
            None,
            [1.0, 150.0],
        ),
        (
            "b18c384nbt-humanv0.bin.gz",
            "humanv0-rank_5k.katago.jsonl",
            Some(&human),
            [1.0, 200.0],
        ),
        (
            "kata1-tf3-b11c768-s11003M-d5973M-7gres.bin.gz",
            "tf3-b11c768.katago.jsonl",
            None,
            [15.0, 100.0],
        ),
    ];
    let tf32 = std::env::var_os("KOSUMI_TRT_NO_TF32").is_none_or(|v| v != "1");
    for (fp16, slack_index) in [(false, 0), (true, 1)] {
        for (model_file, expected_file, meta, slack) in cases {
            let mut slack: f32 = slack[slack_index];
            if tf32 && !fp16 {
                slack = slack.max(15.0);
            }
            let settings = TrtSettings {
                fp16: Some(fp16),
                home_data_dir: Some(root().join("build/trt-home")),
                ..TrtSettings::new()
            };
            let eval = NNEvaluator::load_tensorrt(
                &root().join("reference/model").join(model_file),
                NN_LEN,
                NN_LEN,
                settings,
            )
            .unwrap();
            let label = format!("{model_file} tensorrt fp16 {fp16}");
            compare_eval(&eval, &label, expected_file, meta, 1, slack);
        }
    }
}

/// The three models on Metal (`metal` feature, an Apple GPU). `MF_ENGINE=on` runs Metal Fused,
/// which keeps activations in fp16 as TensorRT's fp16 does, so the slack is TensorRT fp16's
/// until it is measured on a Mac; `MF_ENGINE=off` runs KataGo's MPSGraph net, in f32. Without
/// it, the GPU and the net pick one. `MF_ENGINE=ane` runs the Neural Engine through Core ML
/// where `KOSUMI_COREML_DIR` has the model compiled, and KataGo's MPSGraph net where it does not.
/// `MF_KERNELS=simdgroup` checks Metal Fused's M1 to M4 kernels on an M5.
#[cfg(all(feature = "metal", target_vendor = "apple"))]
#[test]
fn metal_matches_kata_raw_nn() {
    use kosumi_engine::BackendKind;
    let human = SgfMetadata::profile("rank_5k").unwrap();
    let cases = [
        (
            "kata1-b10c128-s1141046784-d204142634.txt.gz",
            "b10c128.katago.jsonl",
            None,
            150.0,
        ),
        (
            "b18c384nbt-humanv0.bin.gz",
            "humanv0-rank_5k.katago.jsonl",
            Some(&human),
            200.0,
        ),
        (
            "kata1-tf3-b11c768-s11003M-d5973M-7gres.bin.gz",
            "tf3-b11c768.katago.jsonl",
            None,
            100.0,
        ),
    ];
    for (model_file, expected_file, meta, slack) in cases {
        let eval = NNEvaluator::load_on(
            &root().join("reference/model").join(model_file),
            NN_LEN,
            NN_LEN,
            BackendKind::Metal,
            WeightPrecision::F16,
        )
        .unwrap();
        let device = eval.device();
        eprintln!("{model_file}: {device}");
        match std::env::var("MF_ENGINE").as_deref() {
            Ok("off") => assert!(device.starts_with("MPSGraph"), "{device}"),
            Ok("on") => assert!(device.starts_with("Metal Fused"), "{device}"),
            Ok("ane") => assert!(
                device.starts_with("Apple Neural Engine")
                    || device.contains("no compiled Core ML model"),
                "{device}"
            ),
            _ => assert!(!device.contains("not used"), "{device}"),
        }
        let label = format!("{model_file} metal");
        compare_eval(&eval, &label, expected_file, meta, 1, slack);
    }
}
