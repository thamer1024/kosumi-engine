//! Compares loaded models with the layer summaries saved from KataGo 1.18.1 by
//! `tools/cpp-probe/model_desc_probe` in `tests/data/model/`.

use std::path::{Path, PathBuf};

use serde_json::{Value, json};

use super::*;

fn repo_root() -> PathBuf {
    Path::new(env!("CARGO_MANIFEST_DIR")).join("../..")
}

/// FNV-1a over the little-endian bytes of each float, as `hashFloats` in the probe.
fn hash_floats(v: &[f32]) -> String {
    let mut h: u64 = 0xcbf2_9ce4_8422_2325;
    for f in v {
        for b in f.to_bits().to_le_bytes() {
            h ^= u64::from(b);
            h = h.wrapping_mul(0x100_0000_01b3);
        }
    }
    format!("{h:016X}")
}

fn activation_index(a: Activation) -> i32 {
    match a {
        Activation::Identity => 0,
        Activation::Relu => 1,
        Activation::Mish => 2,
        Activation::Silu => 3,
        Activation::MishScale8 => 12,
    }
}

#[derive(Default)]
struct Dump(Vec<Value>);

impl Dump {
    fn conv(&mut self, d: &ConvLayerDesc) {
        self.0.push(json!({"kind": "conv", "name": d.name,
            "dims": [d.conv_y_size, d.conv_x_size, d.in_channels, d.out_channels, d.dilation_y, d.dilation_x],
            "w": hash_floats(&d.weights)}));
    }
    fn bn(&mut self, d: &BatchNormLayerDesc) {
        self.0.push(json!({"kind": "bn", "name": d.name, "dims": [d.num_channels], "epsilon": d.epsilon,
            "hasScale": d.has_scale, "hasBias": d.has_bias,
            "mean": hash_floats(&d.mean), "variance": hash_floats(&d.variance),
            "scale": hash_floats(&d.scale), "bias": hash_floats(&d.bias),
            "mergedScale": hash_floats(&d.merged_scale), "mergedBias": hash_floats(&d.merged_bias)}));
    }
    fn act(&mut self, d: &ActivationLayerDesc) {
        self.0.push(
            json!({"kind": "act", "name": d.name, "activation": activation_index(d.activation)}),
        );
    }
    fn matmul(&mut self, d: &MatMulLayerDesc) {
        self.0.push(
            json!({"kind": "matmul", "name": d.name, "dims": [d.in_channels, d.out_channels],
            "w": hash_floats(&d.weights)}),
        );
    }
    fn matbias(&mut self, d: &MatBiasLayerDesc) {
        self.0.push(json!({"kind": "matbias", "name": d.name, "dims": [d.num_channels], "w": hash_floats(&d.weights)}));
    }
    fn trmsnorm(&mut self, d: &TransformerRmsNormDesc) {
        self.0.push(
            json!({"kind": "transformer_rmsnorm", "name": d.name, "dims": [d.num_channels],
            "epsilon": d.epsilon, "w": hash_floats(&d.weight)}),
        );
    }
    fn blocks(&mut self, blocks: &[Block]) {
        for b in blocks {
            match b {
                Block::Ordinary(d) => {
                    self.0
                        .push(json!({"kind": "ordinary_block", "name": d.name}));
                    self.bn(&d.pre_bn);
                    self.act(&d.pre_activation);
                    self.conv(&d.regular_conv);
                    self.bn(&d.mid_bn);
                    self.act(&d.mid_activation);
                    self.conv(&d.final_conv);
                }
                Block::GlobalPooling(d) => {
                    self.0.push(json!({"kind": "gpool_block", "name": d.name}));
                    self.bn(&d.pre_bn);
                    self.act(&d.pre_activation);
                    self.conv(&d.regular_conv);
                    self.conv(&d.gpool_conv);
                    self.bn(&d.gpool_bn);
                    self.act(&d.gpool_activation);
                    self.matmul(&d.gpool_to_bias_mul);
                    self.bn(&d.mid_bn);
                    self.act(&d.mid_activation);
                    self.conv(&d.final_conv);
                }
                Block::TransformerAttention(d) => {
                    let (use_rope, learnable, heads, pairs, theta, freqs) = match &d.rope {
                        Rope::None => (false, false, 0, 0, 0.0, Vec::new()),
                        Rope::Learnable(f) => {
                            (true, true, d.num_kv_heads, d.q_head_dim / 2, 0.0, f.clone())
                        }
                        Rope::Fixed(t) => (true, false, 0, 0, *t, Vec::new()),
                    };
                    self.0.push(
                        json!({"kind": "transformer_attention_block", "name": d.name,
                        "dims": [d.num_heads, d.num_kv_heads, d.q_head_dim, d.v_head_dim],
                        "rope": [use_rope, learnable, heads, pairs],
                        "ropeTheta": theta, "ropeFreqs": hash_floats(&freqs)}),
                    );
                    self.trmsnorm(&d.pre_ln);
                    self.matmul(&d.q_proj);
                    self.matmul(&d.k_proj);
                    self.matmul(&d.v_proj);
                    self.matmul(&d.out_proj);
                }
                Block::TransformerFfn(d) => {
                    self.0.push(json!({"kind": "transformer_ffn_block", "name": d.name,
                        "dims": [d.num_channels, d.ffn_channels], "swiglu": d.linear_gate.is_some()}));
                    self.trmsnorm(&d.pre_ln);
                    self.matmul(&d.linear1);
                    if let Some(g) = &d.linear_gate {
                        self.matmul(g);
                    }
                    self.matmul(&d.linear2);
                }
                Block::NestedBottleneck(d) => {
                    self.0.push(json!({"kind": "nested_bottleneck_block", "name": d.name, "dims": [d.num_blocks]}));
                    self.bn(&d.pre_bn);
                    self.act(&d.pre_activation);
                    self.conv(&d.pre_conv);
                    self.blocks(&d.blocks);
                    self.bn(&d.post_bn);
                    self.act(&d.post_activation);
                    self.conv(&d.post_conv);
                }
            }
        }
    }

    /// The same lines as `model_desc_probe`.
    fn model(m: &ModelDesc) -> Vec<Value> {
        let mut d = Self::default();
        let p = &m.post_process_params;
        d.0.push(json!({"kind": "model", "name": m.name, "version": m.model_version,
            "dims": [m.num_input_channels, m.num_input_global_channels, m.num_input_meta_channels,
                m.num_policy_channels, m.num_value_channels, m.num_score_value_channels,
                m.num_ownership_channels, m.meta_encoder_version],
            "prefer": [m.prefer_pass_alive_under_suicide_rules, m.prefer_exclude_territory_adjacent_to_atari],
            "post": [p.td_score_multiplier, p.score_mean_multiplier, p.score_stdev_multiplier, p.lead_multiplier,
                p.variance_time_multiplier, p.shortterm_value_error_multiplier, p.shortterm_score_error_multiplier]}));
        let t = &m.trunk;
        d.0.push(
            json!({"kind": "trunk", "name": t.name, "dims": [t.num_blocks, t.trunk_num_channels,
            t.mid_num_channels, t.regular_num_channels, t.gpool_num_channels]}),
        );
        d.conv(&t.initial_conv);
        d.matmul(&t.initial_mat_mul);
        if let Some(e) = &t.sgf_metadata_encoder {
            d.0.push(json!({"kind": "sgf_metadata_encoder", "name": e.name,
                "dims": [e.meta_encoder_version, e.num_input_meta_channels]}));
            d.matmul(&e.mul1);
            d.matbias(&e.bias1);
            d.act(&e.act1);
            d.matmul(&e.mul2);
            d.matbias(&e.bias2);
            d.act(&e.act2);
            d.matmul(&e.mul3);
        }
        d.blocks(&t.blocks);
        match &t.trunk_tip {
            TrunkTip::BatchNorm(bn) => d.bn(bn),
            TrunkTip::RmsNorm(n) => d.0.push(json!({"kind": "rmsnorm", "name": n.name,
                "dims": [n.num_channels], "epsilon": n.epsilon, "spatial": n.spatial,
                "gamma": hash_floats(&n.gamma), "beta": hash_floats(&n.beta)})),
        }
        d.act(&t.trunk_tip_activation);
        let ph = &m.policy_head;
        d.0.push(json!({"kind": "policy_head", "name": ph.name, "dims": [ph.policy_out_channels]}));
        d.conv(&ph.p1_conv);
        d.conv(&ph.g1_conv);
        d.bn(&ph.g1_bn);
        d.act(&ph.g1_activation);
        d.matmul(&ph.gpool_to_bias_mul);
        d.bn(&ph.p1_bn);
        d.act(&ph.p1_activation);
        d.conv(&ph.p2_conv);
        d.matmul(&ph.gpool_to_pass_mul);
        if let (Some(b), Some(a), Some(m2)) = (
            &ph.gpool_to_pass_bias,
            &ph.pass_activation,
            &ph.gpool_to_pass_mul2,
        ) {
            d.matbias(b);
            d.act(a);
            d.matmul(m2);
        }
        let vh = &m.value_head;
        d.0.push(json!({"kind": "value_head", "name": vh.name}));
        d.conv(&vh.v1_conv);
        d.bn(&vh.v1_bn);
        d.act(&vh.v1_activation);
        d.matmul(&vh.v2_mul);
        d.matbias(&vh.v2_bias);
        d.act(&vh.v2_activation);
        d.matmul(&vh.v3_mul);
        d.matbias(&vh.v3_bias);
        d.matmul(&vh.sv3_mul);
        d.matbias(&vh.sv3_bias);
        d.conv(&vh.v_ownership_conv);
        d.0
    }
}

fn compare_with_katago(model_file: &str) {
    let root = repo_root();
    let stem = model_file.split('.').next().unwrap();
    let expected =
        std::fs::read_to_string(root.join(format!("tests/data/model/{stem}.desc.jsonl"))).unwrap();
    let model = ModelDesc::load(&root.join("reference/model").join(model_file)).unwrap();
    let actual = Dump::model(&model);
    let expected: Vec<Value> = expected
        .lines()
        .map(|l| serde_json::from_str(l).unwrap())
        .collect();
    for (n, (e, a)) in expected.iter().zip(&actual).enumerate() {
        // The probe prints the epsilon as a double; compare it as a float.
        let mut e = e.clone();
        if let Some(eps) = e.get("epsilon").and_then(Value::as_f64) {
            e["epsilon"] = json!(eps as f32);
        }
        assert_eq!(&e, a, "{model_file} layer line {n}");
    }
    assert_eq!(
        expected.len(),
        actual.len(),
        "{model_file} number of layer lines"
    );
}

#[test]
fn text_model_matches_katago() {
    compare_with_katago("kata1-b10c128-s1141046784-d204142634.txt.gz");
}

#[test]
fn binary_human_model_matches_katago() {
    compare_with_katago("b18c384nbt-humanv0.bin.gz");
}

#[test]
fn transformer_model_matches_katago() {
    compare_with_katago("kata1-tf3-b11c768-s11003M-d5973M-7gres.bin.gz");
}

#[test]
fn bad_files_give_katago_messages() {
    let e = ModelDesc::load(Path::new("model.onnx")).unwrap_err();
    assert!(e.0.ends_with("Only the TensorRT and ONNX backends can load .onnx model files, KataGo normally requires a .bin.gz model."));
    let e = ModelDesc::load(Path::new("model.zip")).unwrap_err();
    assert!(
        e.0.starts_with(
            "Error loading or parsing model file model.zip: Model file should end with"
        )
    );
    let e = ModelDesc::read(b"bad! 8", false).unwrap_err();
    assert_eq!(
        e.0,
        "Model name must contain only alphanumeric characters, underscores, and hyphens: bad!"
    );
    let e = ModelDesc::read(b"m eight", false).unwrap_err();
    assert!(e.0.starts_with("Model failed to parse name or version."));
    let e = ModelDesc::read(b"m 99", false).unwrap_err();
    assert!(e.0.contains("requires a newer KataGo version"));
}
