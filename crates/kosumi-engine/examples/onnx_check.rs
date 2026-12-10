//! Writes a model as ONNX with inputs and the CPU backend's outputs for them, for
//! `tools/onnx-check.py` to run the graph in ONNX Runtime and compare.
//!
//! `cargo run --release --example onnx_check -- MODEL OUT_DIR [exact|masked] [nchw|nhwc] [scale8]`
//!
//! Masked runs three boards, 19×19, 13×13 and 9×9, in a 19×19 input; exact runs three 19×19.

use std::fs;
use std::path::{Path, PathBuf};

use kosumi_engine::nn::backend::NetInput;
use kosumi_engine::nn::onnx::{OnnxParams, export, reference_outputs};

const LEN: usize = 19;
const BATCH: usize = 3;
const SPATIAL: usize = 22;
const GLOBAL: usize = 19;
const META: usize = 192;

/// A fixed pseudo-random sequence in `[0, 1)`.
struct Lcg(u64);

impl Lcg {
    fn next(&mut self) -> f32 {
        self.0 = self
            .0
            .wrapping_mul(6_364_136_223_846_793_005)
            .wrapping_add(1_442_695_040_888_963_407);
        #[expect(clippy::cast_precision_loss, reason = "24 bits fit exactly")]
        let v = (self.0 >> 40) as f32;
        v / 16_777_216.0
    }
}

fn write_f32(path: &Path, values: &[f32]) {
    let bytes: Vec<u8> = values.iter().flat_map(|v| v.to_le_bytes()).collect();
    fs::write(path, bytes).expect("write");
}

fn main() {
    let args: Vec<String> = std::env::args().collect();
    let model = PathBuf::from(args.get(1).expect("MODEL"));
    let out = PathBuf::from(args.get(2).expect("OUT_DIR"));
    let exact = args.get(3).is_some_and(|a| a == "exact");
    let nhwc = args.get(4).is_none_or(|a| a == "nhwc");
    let scale8 = args.get(5).is_some_and(|a| a == "scale8");
    fs::create_dir_all(&out).expect("out dir");

    let params = OnnxParams {
        x_len: 19,
        y_len: 19,
        require_exact_nn_len: exact,
        transformer_nhwc: nhwc,
        scale8,
    };
    let onnx = export(&model, &params).expect("export");
    fs::write(out.join("model.onnx"), &onnx.bytes).expect("write model");

    let sizes = if exact { [19, 19, 19] } else { [19, 13, 9] };
    let mut rng = Lcg(12345);
    // NHWC for the CPU; channel 0 is the board mask, the rest sparse 0/1 on the board.
    let mut spatial = vec![0.0f32; BATCH * LEN * LEN * SPATIAL];
    for (b, &size) in sizes.iter().enumerate() {
        for y in 0..size {
            for x in 0..size {
                let at = ((b * LEN + y) * LEN + x) * SPATIAL;
                spatial[at] = 1.0;
                for c in 1..SPATIAL {
                    spatial[at + c] = if rng.next() < 0.2 { 1.0 } else { 0.0 };
                }
            }
        }
    }
    let global: Vec<f32> = (0..BATCH * GLOBAL)
        .map(|_| if rng.next() < 0.3 { 1.0 } else { 0.0 })
        .collect();
    let meta: Vec<f32> = (0..BATCH * META)
        .map(|_| if rng.next() < 0.1 { 1.0 } else { 0.0 })
        .collect();
    let has_meta = onnx.bytes.windows(9).any(|w| w == b"InputMeta");
    let input = NetInput {
        batch: BATCH,
        x_len: LEN,
        y_len: LEN,
        spatial: &spatial,
        global: &global,
        meta: has_meta.then_some(&meta[..]),
    };
    let reference = reference_outputs(&model, &input).expect("reference");

    let mut nchw = vec![0.0f32; spatial.len()];
    for b in 0..BATCH {
        for p in 0..LEN * LEN {
            for c in 0..SPATIAL {
                nchw[(b * SPATIAL + c) * LEN * LEN + p] =
                    spatial[(b * LEN * LEN + p) * SPATIAL + c];
            }
        }
    }
    let mask: Vec<f32> = spatial.iter().step_by(SPATIAL).copied().collect();
    write_f32(&out.join("InputSpatial.bin"), &nchw);
    write_f32(&out.join("InputGlobal.bin"), &global);
    if has_meta {
        write_f32(&out.join("InputMeta.bin"), &meta);
    }
    write_f32(&out.join("InputMask.bin"), &mask);
    write_f32(&out.join("policy.bin"), &reference.policy);
    write_f32(&out.join("policy_pass.bin"), &reference.policy_pass);
    write_f32(&out.join("value.bin"), &reference.value);
    write_f32(&out.join("score_value.bin"), &reference.score_value);
    write_f32(&out.join("ownership.bin"), &reference.ownership);
    let names = |v: &[String]| v.join("\n");
    fs::write(
        out.join("fp32_nodes.txt"),
        format!(
            "{}\n--\n{}\n",
            names(&onnx.trunk_tip_and_head_node_names),
            names(&onnx.rms_norm_node_names)
        ),
    )
    .expect("write names");
    println!(
        "wrote {} ({} bytes), batch {BATCH}, sizes {sizes:?}, exact {exact}, nhwc {nhwc}, scale8 {scale8}",
        out.join("model.onnx").display(),
        onnx.bytes.len()
    );
}
