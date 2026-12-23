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

fn reader(data: &[u8], binary_floats: bool) -> Reader<'_> {
    Reader {
        data,
        pos: 0,
        binary_floats,
    }
}

#[test]
fn subnormal_weights_are_read_as_zero() {
    let smallest = f32::MIN_POSITIVE;
    let floats = [1e-40, -1e-45, smallest, -2.5];
    let expected = [0.0, 0.0, smallest, -2.5];
    let mut binary = b"@BIN@".to_vec();
    binary.extend(floats.iter().flat_map(|f| f.to_le_bytes()));
    assert_eq!(reader(&binary, true).floats(4, "w").unwrap(), expected);
    let text = floats.map(|f| format!("{f:e}")).join(" ");
    let read = reader(text.as_bytes(), false).floats(4, "w").unwrap();
    assert_eq!(read, expected);
}

#[test]
fn layers_too_large_are_errors_before_their_weights_are_read() {
    let conv = |sizes: &str| {
        let text = format!("c {sizes} 1 1");
        ConvLayerDesc::read(&mut reader(text.as_bytes(), true)).unwrap_err()
    };
    assert_eq!(conv("1025 1 1 1").0, "c: convolution filter size too large");
    assert_eq!(
        conv("1 1 1048577 1").0,
        "c: number of in or out channels too large"
    );
    assert_eq!(conv("3 3 65536 65536").0, "c: too many convolution weights");
    // The largest allowed is only short of its weights.
    assert!(conv("1023 1023 1 1").0.contains("could not read float"));
    let matmul = |sizes: &str| {
        let text = format!("m {sizes}");
        MatMulLayerDesc::read(&mut reader(text.as_bytes(), true)).unwrap_err()
    };
    assert_eq!(
        matmul("1 1048577").0,
        "m: number of in or out channels too large"
    );
    assert_eq!(matmul("65536 32768").0, "m: too many matmul weights");
    assert!(matmul("65536 32767").0.contains("could not read float"));
}

/// A matmul layer of ones, as text.
fn matmul_text(inputs: usize, outputs: usize) -> String {
    format!("m {inputs} {outputs} {}", "1 ".repeat(inputs * outputs))
}

/// A norm of ones, as text.
fn norm_text(channels: usize) -> String {
    format!("n {channels} 0.001 {}", "1 ".repeat(channels))
}

#[test]
fn attention_layers_must_have_the_trunks_channels() {
    let read = |heads: usize, [norm, q, k, v, out]: [usize; 5]| {
        let layers = [
            norm_text(norm),
            matmul_text(q, 2),
            matmul_text(k, 2),
            matmul_text(v, 2),
            matmul_text(2, out),
        ];
        let text = format!("a {heads} 1 2 2 0 0 {}", layers.join(" "));
        TransformerAttentionDesc::read(&mut reader(text.as_bytes(), false)).map_err(|e| e.0)
    };
    assert!(read(1, [4; 5]).is_ok());
    for (channels, error) in [
        ([3, 4, 4, 4, 4], "preLN.numChannels (3)"),
        ([4, 4, 3, 4, 4], "kProj.inChannels (3)"),
        ([4, 4, 4, 3, 4], "vProj.inChannels (3)"),
        ([4, 4, 4, 4, 3], "outProj.outChannels (3)"),
    ] {
        let expected = format!("a: {error} != qProj.inChannels (4)");
        assert_eq!(read(1, channels).unwrap_err(), expected);
    }
    assert_eq!(
        read(4097, [4; 5]).unwrap_err(),
        "a: transformer attention head count or head dim too large"
    );
}

#[test]
fn a_feed_forward_norm_must_have_the_blocks_channels() {
    let read = |norm: usize| {
        let text = format!(
            "f 4 2 0 {} {} {}",
            norm_text(norm),
            matmul_text(4, 2),
            matmul_text(2, 4)
        );
        TransformerFfnDesc::read(&mut reader(text.as_bytes(), false)).map_err(|e| e.0)
    };
    assert!(read(4).is_ok());
    assert_eq!(
        read(3).unwrap_err(),
        "f: preLN.numChannels (3) != numChannels (4)"
    );
}

#[test]
fn the_hash_is_of_the_bytes_whether_or_not_the_work_succeeds() {
    // FIPS 180-4's example for "abc".
    const ABC: &str = "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad";
    let (done, sha256) = with_sha256(b"abc", || 7);
    assert_eq!((done, sha256.as_str()), (7, ABC));
    let (failed, sha256) = with_sha256(b"abc", || Err::<(), _>("broken"));
    assert_eq!((failed, sha256.as_str()), (Err("broken"), ABC));
}

#[test]
fn a_loaded_model_has_the_hash_of_its_file() {
    let path = repo_root().join("reference/model/kata1-b10c128-s1141046784-d204142634.txt.gz");
    let model = ModelDesc::load(&path).unwrap();
    let (_, expected) = with_sha256(&std::fs::read(path).unwrap(), || ());
    assert_eq!(model.sha256, expected);
}
