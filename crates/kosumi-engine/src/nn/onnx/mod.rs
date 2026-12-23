//! Writes a model as an ONNX graph, as KataGo 1.19.0 does for its TensorRT backend
//! (`cpp/neuralnet/onnxmodelbuilder.cpp` `OnnxModelBuilder::build`), so that TensorRT builds
//! the same network from it. Only writing; KataGo's reading of `.onnx` model files is not
//! needed (`DIFFERENCES.md`).

mod graph;
mod info;
mod proto;

use std::collections::HashSet;
use std::path::Path;

use super::desc::{Block, ModelDesc, ModelError, TrunkTip};
use graph::{Builder, INPUT_MASK};
use proto::Msg;

/// KataGo `KATAGO_METADATA_VERSION`.
const METADATA_VERSION: i32 = 1;
/// KataGo `onnx::IR_VERSION_2023_5_5`.
const IR_VERSION: i64 = 9;
/// The default domain's operator set KataGo writes.
const OPSET: i64 = 20;
/// The attention mask's large negative, exact in fp16. KataGo `InputMask/biasbig`.
const MASK_BIAS_BIG: f32 = 3.0e4;

/// How the graph is built. KataGo `OnnxModelBuilder::BuildParams`.
#[derive(Debug, Clone, Copy, PartialEq, Eq)]
pub struct OnnxParams {
    /// Width of the net's inputs.
    pub x_len: i32,
    /// Height of the net's inputs.
    pub y_len: i32,
    /// Every board fills the inputs, so the graph does no masking.
    pub require_exact_nn_len: bool,
    /// Run the trunk channel-last when it has transformer blocks (KataGo's
    /// `trtTransformerNHWC`, default true).
    pub transformer_nhwc: bool,
    /// Apply scale 8 first where it keeps the net the same, as KataGo's TensorRT backend
    /// does to every model it loads (`ModelDesc::applyScale8ToReduceActivations`).
    pub scale8: bool,
}

/// A written graph. KataGo `OnnxModelBuilder::Result`.
#[derive(Debug, Clone)]
pub struct OnnxModel {
    /// The serialized `ModelProto`.
    pub bytes: Vec<u8>,
    /// The nodes from the trunk tip to the outputs, which TensorRT may keep in f32.
    pub trunk_tip_and_head_node_names: Vec<String>,
    /// The square, reduce and square-root nodes of the RMS norms, kept in f32.
    pub rms_norm_node_names: Vec<String>,
    /// The nodes that multiply an activation by the mask, without those kept in f32 above.
    /// Not in KataGo, which leaves their precision to TensorRT: an fp16 engine runs them in
    /// fp16 (`nn::trt`, DIFFERENCES.md). Empty when the graph does no masking.
    pub mask_node_names: Vec<String>,
}

/// Loads a model file and writes it as an ONNX graph.
///
/// # Errors
///
/// The model cannot be loaded, or has a part the ONNX graph cannot express.
pub fn export(path: &Path, params: &OnnxParams) -> Result<OnnxModel, ModelError> {
    let mut desc = ModelDesc::load(path)?;
    let scale8 = params.scale8 && desc.apply_scale8_to_reduce_activations()?;
    build(&desc, &desc.sha256, params, scale8)
}

/// KataGo `%.17g`, and `%.9g` for floats: enough digits to read back exactly.
fn format_g(v: f64, precision: usize) -> String {
    if v == 0.0 || !v.is_finite() {
        return format!("{v}");
    }
    let e = format!("{:.*e}", precision - 1, v);
    let (mantissa, exp) = e.split_once('e').unwrap_or((&e, "0"));
    let exp: i32 = exp.parse().unwrap_or(0);
    let p = i32::try_from(precision).unwrap_or(17);
    let trim = |s: &str| -> String {
        if s.contains('.') {
            s.trim_end_matches('0').trim_end_matches('.').to_owned()
        } else {
            s.to_owned()
        }
    };
    if exp < -4 || exp >= p {
        let sign = if exp < 0 { '-' } else { '+' };
        format!("{}e{sign}{:02}", trim(mantissa), exp.abs())
    } else {
        let decimals = usize::try_from(p - 1 - exp).unwrap_or(0);
        trim(&format!("{v:.decimals$}"))
    }
}

pub(crate) fn has_transformer(blocks: &[Block]) -> bool {
    blocks.iter().any(|b| match b {
        Block::TransformerAttention(_) | Block::TransformerFfn(_) => true,
        Block::NestedBottleneck(nb) => has_transformer(&nb.blocks),
        _ => false,
    })
}

/// The `katago.` metadata ahead of the node lists. KataGo `OnnxModelBuilder::build`.
fn metadata(
    desc: &ModelDesc,
    sha256: &str,
    p: &OnnxParams,
    nhwc: bool,
    scale8: bool,
) -> Vec<(&'static str, String)> {
    let pp = &desc.post_process_params;
    let d = |v: f64| format_g(v, 17);
    vec![
        ("katago.metadataVersion", METADATA_VERSION.to_string()),
        ("katago.name", desc.name.clone()),
        ("katago.info.sourceSha256", sha256.to_owned()),
        ("katago.modelVersion", desc.model_version.to_string()),
        (
            "katago.numInputChannels",
            desc.num_input_channels.to_string(),
        ),
        (
            "katago.numInputGlobalChannels",
            desc.num_input_global_channels.to_string(),
        ),
        (
            "katago.numInputMetaChannels",
            desc.num_input_meta_channels.to_string(),
        ),
        (
            "katago.numPolicyChannels",
            desc.num_policy_channels.to_string(),
        ),
        (
            "katago.numValueChannels",
            desc.num_value_channels.to_string(),
        ),
        (
            "katago.numScoreValueChannels",
            desc.num_score_value_channels.to_string(),
        ),
        (
            "katago.numOwnershipChannels",
            desc.num_ownership_channels.to_string(),
        ),
        (
            "katago.metaEncoderVersion",
            desc.meta_encoder_version.to_string(),
        ),
        (
            "katago.preferPassAliveUnderSuicideRules",
            desc.prefer_pass_alive_under_suicide_rules.to_string(),
        ),
        (
            "katago.preferExcludeTerritoryAdjacentToAtari",
            desc.prefer_exclude_territory_adjacent_to_atari.to_string(),
        ),
        (
            "katago.postProcess.tdScoreMultiplier",
            d(pp.td_score_multiplier),
        ),
        (
            "katago.postProcess.scoreMeanMultiplier",
            d(pp.score_mean_multiplier),
        ),
        (
            "katago.postProcess.scoreStdevMultiplier",
            d(pp.score_stdev_multiplier),
        ),
        ("katago.postProcess.leadMultiplier", d(pp.lead_multiplier)),
        (
            "katago.postProcess.varianceTimeMultiplier",
            d(pp.variance_time_multiplier),
        ),
        (
            "katago.postProcess.shorttermValueErrorMultiplier",
            d(pp.shortterm_value_error_multiplier),
        ),
        (
            "katago.postProcess.shorttermScoreErrorMultiplier",
            d(pp.shortterm_score_error_multiplier),
        ),
        (
            "katago.postProcess.outputScaleMultiplier",
            format_g(f64::from(pp.output_scale_multiplier), 9),
        ),
        ("katago.build.nnXLen", p.x_len.to_string()),
        ("katago.build.nnYLen", p.y_len.to_string()),
        (
            "katago.build.requireExactNNLen",
            p.require_exact_nn_len.to_string(),
        ),
        ("katago.build.transformerNHWC", nhwc.to_string()),
        ("katago.build.scale8Applied", scale8.to_string()),
        (
            "katago.info.arch.trunkSpatialConvDepth",
            d(info::trunk_spatial_conv_depth(&desc.trunk)),
        ),
        (
            "katago.info.arch.numParameters",
            info::num_parameters(desc).to_string(),
        ),
        (
            "katago.info.arch.hasAnyTransformerBlocks",
            has_transformer(&desc.trunk.blocks).to_string(),
        ),
        (
            "katago.info.arch.hasAnyNestedBottleneckBlocks",
            desc.trunk
                .blocks
                .iter()
                .any(|b| matches!(b, Block::NestedBottleneck(_)))
                .to_string(),
        ),
    ]
}

/// A graph input or output `[batch, c, h, w]` in f32. KataGo's `addInput` and `markOutput`.
fn value_info(name: &str, dims: [i64; 3]) -> Msg {
    let mut shape = Msg::default();
    let mut batch = Msg::default();
    batch.str(2, "batch");
    shape.msg(1, &batch);
    for d in dims {
        let mut dim = Msg::default();
        dim.int(1, d);
        shape.msg(1, &dim);
    }
    let mut tensor = Msg::default();
    tensor.int(1, 1).msg(2, &shape);
    let mut ty = Msg::default();
    ty.msg(1, &tensor);
    let mut vi = Msg::default();
    vi.str(1, name).msg(2, &ty);
    vi
}

/// The mask's sums, scales and attention bias. KataGo's "Mask-derived features".
fn mask_features(b: &mut Builder, attention: bool) {
    if b.exact {
        #[expect(clippy::cast_precision_loss, reason = "board sizes are small")]
        let width = (b.x_len as f32 * b.y_len as f32).sqrt();
        b.mask_scale = b.add_scalar("InputMask/scale", width * 0.1 - 1.4);
        b.mask_quad = b.add_scalar(
            "InputMask/quad",
            (width - 14.0) * (width - 14.0) * 0.01 - 0.1,
        );
        return;
    }
    let out = b.uniq("InputMask/sum");
    b.mask_sum = b.reduce_hw("ReduceSum", INPUT_MASK, out, "InputMask/sum");
    let out = b.uniq("InputMask/mean");
    b.mask_mean = b.reduce_hw("ReduceMean", INPUT_MASK, out, "InputMask/mean");
    b.rms_norm.push("InputMask/mean".to_owned());
    let sum = b.mask_sum.clone();
    let width = b.op("Sqrt", &[&sum], "InputMask/width");
    let scaled = |b: &mut Builder, x: &str, w: f32, bias: f32, names: [&str; 4]| {
        let w_name = b.uniq(names[0]);
        let w = b.add_scalar(&w_name, w);
        let b_name = b.uniq(names[1]);
        let bias = b.add_scalar(&b_name, bias);
        let m = b.op("Mul", &[x, &w], names[2]);
        b.op("Add", &[&m, &bias], names[3])
    };
    b.mask_scale = scaled(
        b,
        &width,
        0.1,
        -1.4,
        [
            "InputMask/scaleW",
            "InputMask/scaleB",
            "InputMask/scalemul",
            "InputMask/scale",
        ],
    );
    let c14_name = b.uniq("InputMask/c14");
    let c14 = b.add_scalar(&c14_name, -14.0);
    let shifted = b.op("Add", &[&width, &c14], "InputMask/centershift");
    let sq = b.op("Mul", &[&shifted, &shifted], "InputMask/centersquare");
    b.mask_quad = scaled(
        b,
        &sq,
        0.01,
        -0.1,
        [
            "InputMask/quadW",
            "InputMask/quadB",
            "InputMask/quadmul",
            "InputMask/quad",
        ],
    );
    if attention {
        // (mask - 1) × 3e4: 0 on the board, a large negative off it.
        let one_name = b.uniq("InputMask/biasone");
        let one = b.add_scalar(&one_name, -1.0);
        let shift = b.op("Add", &[INPUT_MASK, &one], "InputMask/biasshift");
        let big_name = b.uniq("InputMask/biasbig");
        let big = b.add_scalar(&big_name, MASK_BIAS_BIG);
        let nchw = b.op("Mul", &[&shift, &big], "InputMask/biasnchw");
        let seq = i64::from(b.x_len * b.y_len);
        b.mask_bias = b.reshape(&nchw, &[0, 1, 1, seq], "InputMask/bias");
    }
}

/// An `Identity` node and a graph output, so that the output has its expected name.
fn mark_output(b: &mut Builder, outputs: &mut Vec<Msg>, tensor: &str, name: &str, dims: [i64; 3]) {
    b.node(
        "Identity",
        &[tensor],
        name.to_owned(),
        &format!("{name}/out"),
    );
    outputs.push(value_info(name, dims));
}

/// Builds the graph of a loaded model, to which scale 8 has been applied when `scale8`.
/// KataGo `OnnxModelBuilder::build`.
///
/// # Errors
///
/// The model has a part the ONNX graph cannot express.
pub(crate) fn build(
    desc: &ModelDesc,
    sha256: &str,
    p: &OnnxParams,
    scale8: bool,
) -> Result<OnnxModel, ModelError> {
    let nhwc = p.transformer_nhwc && has_transformer(&desc.trunk.blocks);
    let (x, y) = (i64::from(p.x_len), i64::from(p.y_len));
    let mut b = Builder::new(p.x_len, p.y_len, p.require_exact_nn_len);

    // Inputs; InputMask last, as KataGo declares it for ONNX Runtime's OpenVINO provider.
    let has_meta = desc.meta_encoder_version > 0;
    let mut inputs = vec![
        value_info("InputSpatial", [i64::from(desc.num_input_channels), y, x]),
        value_info(
            "InputGlobal",
            [i64::from(desc.num_input_global_channels), 1, 1],
        ),
    ];
    if has_meta {
        inputs.push(value_info(
            "InputMeta",
            [i64::from(desc.num_input_meta_channels), 1, 1],
        ));
    }
    inputs.push(value_info(INPUT_MASK, [1, y, x]));

    let attention = !b.exact && has_transformer(&desc.trunk.blocks);
    mask_features(&mut b, attention);

    // Trunk.
    let trunk = &desc.trunk;
    let conv = b.conv("InputSpatial", &trunk.initial_conv, false);
    let mat = b.mat_mul("InputGlobal", &trunk.initial_mat_mul);
    let mut cur = b.elementwise("Add", &conv, &mat, &format!("{}/initbias", trunk.name));
    if has_meta {
        let encoder = trunk.sgf_metadata_encoder.as_ref().ok_or_else(|| {
            ModelError("OnnxModelBuilder: model has no SGF metadata encoder".to_owned())
        })?;
        let meta = b.sgf_metadata_encoder("InputMeta", encoder);
        cur = b.elementwise("Add", &cur, &meta, &format!("{}/initmetabias", trunk.name));
    }
    if nhwc {
        cur = b.nchw_to_nhwc(&cur, &format!("{}/trunk", trunk.name));
    }
    cur = b.block_stack(&cur, &trunk.blocks, nhwc)?;
    if nhwc {
        cur = b.nhwc_to_nchw(&cur, &format!("{}/trunk", trunk.name));
    }

    let head_start = b.node_count();
    let tip = match &trunk.trunk_tip {
        TrunkTip::BatchNorm(bn) => {
            let t = b.batch_norm(&cur, bn, false);
            let t = b.activation(&t, &trunk.trunk_tip_activation);
            b.mask(&t, &format!("{}/tip", trunk.name))
        }
        TrunkTip::RmsNorm(rms) => {
            b.trunk_tip_rms_norm(&cur, rms, trunk.trunk_tip_activation.activation)?
        }
    };
    let mut outputs = Vec::new();
    policy_head(&mut b, &mut outputs, desc, &tip, [x, y]);
    value_head(&mut b, &mut outputs, desc, &tip, [x, y]);
    b.trunk_tip_and_head = b.names_since(head_start);

    let mut meta = metadata(desc, sha256, p, nhwc, scale8);
    meta.push((
        "katago.fp32Nodes.trunkTipAndHead",
        b.trunk_tip_and_head.join("\n"),
    ));
    meta.push(("katago.fp32Nodes.rmsNorm", b.rms_norm.join("\n")));

    let mut g = Msg::default();
    for n in &b.nodes {
        g.msg(1, n);
    }
    g.str(
        2,
        if desc.name.is_empty() {
            "katago"
        } else {
            &desc.name
        },
    );
    g.0.extend_from_slice(&b.initializers.0);
    for i in &inputs {
        g.msg(11, i);
    }
    for o in &outputs {
        g.msg(12, o);
    }
    let mut model = Msg::default();
    model.int(1, IR_VERSION).str(2, "katago").msg(7, &g);
    let mut opset = Msg::default();
    opset.str(1, "").int(2, OPSET);
    model.msg(8, &opset);
    for (k, v) in &meta {
        let mut e = Msg::default();
        e.str(1, k).str(2, v);
        model.msg(14, &e);
    }
    let kept_in_f32: HashSet<&str> = b
        .trunk_tip_and_head
        .iter()
        .chain(&b.rms_norm)
        .map(String::as_str)
        .collect();
    let mask_node_names = b
        .mask_nodes
        .iter()
        .filter(|n| !kept_in_f32.contains(n.as_str()))
        .cloned()
        .collect();
    Ok(OnnxModel {
        bytes: model.0,
        mask_node_names,
        trunk_tip_and_head_node_names: b.trunk_tip_and_head,
        rms_norm_node_names: b.rms_norm,
    })
}

/// KataGo's policy head in `OnnxModelBuilder::build`.
fn policy_head(
    b: &mut Builder,
    outputs: &mut Vec<Msg>,
    desc: &ModelDesc,
    tip: &str,
    [x, y]: [i64; 2],
) {
    let ph = &desc.policy_head;
    let p1 = b.conv(tip, &ph.p1_conv, false);
    let g1 = b.conv(tip, &ph.g1_conv, false);
    let g1 = b.batch_norm(&g1, &ph.g1_bn, false);
    let g1 = b.activation(&g1, &ph.g1_activation);
    let g1 = b.mask(&g1, &format!("{}/g1", ph.name));
    let gpool = b.gpool(&g1, &format!("{}/g", ph.name), false);
    let gbias = b.mat_mul(&gpool, &ph.gpool_to_bias_mul);
    let p1b = b.elementwise("Add", &p1, &gbias, &format!("{}/gpbias", ph.name));
    let p1b = b.batch_norm(&p1b, &ph.p1_bn, false);
    let p1b = b.activation(&p1b, &ph.p1_activation);
    let p1b = b.mask(&p1b, &format!("{}/p1", ph.name));
    let p2 = b.conv(&p1b, &ph.p2_conv, false);
    let pass = match (
        &ph.gpool_to_pass_bias,
        &ph.pass_activation,
        &ph.gpool_to_pass_mul2,
    ) {
        (Some(bias), Some(act), Some(mul2)) if desc.model_version >= 15 => {
            let pm = b.mat_mul(&gpool, &ph.gpool_to_pass_mul);
            let pm = b.mat_bias(&pm, bias);
            let pm = b.activation(&pm, act);
            b.mat_mul(&pm, mul2)
        }
        _ => b.mat_mul(&gpool, &ph.gpool_to_pass_mul),
    };
    let c = i64::from(ph.policy_out_channels);
    mark_output(b, outputs, &pass, "OutputPolicyPass", [c, 1, 1]);
    mark_output(b, outputs, &p2, "OutputPolicy", [c, y, x]);
}

/// KataGo's value head in `OnnxModelBuilder::build`.
fn value_head(
    b: &mut Builder,
    outputs: &mut Vec<Msg>,
    desc: &ModelDesc,
    tip: &str,
    [x, y]: [i64; 2],
) {
    let vh = &desc.value_head;
    let v1 = b.conv(tip, &vh.v1_conv, false);
    let v1 = b.batch_norm(&v1, &vh.v1_bn, false);
    let v1 = b.activation(&v1, &vh.v1_activation);
    let v1 = b.mask(&v1, &format!("{}/v1", vh.name));
    let gpool = b.gpool(&v1, &format!("{}/v", vh.name), true);
    let v2 = b.mat_mul(&gpool, &vh.v2_mul);
    let v2 = b.mat_bias(&v2, &vh.v2_bias);
    let v2 = b.activation(&v2, &vh.v2_activation);
    let v3 = b.mat_mul(&v2, &vh.v3_mul);
    let v3 = b.mat_bias(&v3, &vh.v3_bias);
    let sv3 = b.mat_mul(&v2, &vh.sv3_mul);
    let sv3 = b.mat_bias(&sv3, &vh.sv3_bias);
    let ownership = b.conv(&v1, &vh.v_ownership_conv, false);
    let channels = |c: i32| i64::from(c);
    mark_output(
        b,
        outputs,
        &v3,
        "OutputValue",
        [channels(desc.num_value_channels), 1, 1],
    );
    mark_output(
        b,
        outputs,
        &sv3,
        "OutputScoreValue",
        [channels(desc.num_score_value_channels), 1, 1],
    );
    mark_output(
        b,
        outputs,
        &ownership,
        "OutputOwnership",
        [channels(desc.num_ownership_channels), y, x],
    );
}

/// The CPU backend's raw outputs for `input`, to check a runtime that runs the written graph.
///
/// # Errors
///
/// The model cannot be loaded.
pub fn reference_outputs(
    path: &Path,
    input: &super::backend::NetInput<'_>,
) -> Result<super::backend::NetOutput, ModelError> {
    let desc = ModelDesc::load(path)?;
    let net = super::compute::Network::new(&desc, super::compute::WeightPrecision::F32)?;
    Ok(net.apply(input))
}

#[cfg(test)]
mod tests {
    use super::*;

    #[test]
    fn formats_as_printf_g() {
        assert_eq!(format_g(20.0, 17), "20");
        assert_eq!(format_g(0.25, 17), "0.25");
        assert_eq!(format_g(0.1, 17), "0.10000000000000001");
        assert_eq!(format_g(1e-5, 17), "1.0000000000000001e-05");
        assert_eq!(format_g(1.5e20, 9), "1.5e+20");
        assert_eq!(format_g(f64::from(1.0f32), 9), "1");
        assert_eq!(format_g(-2.5, 9), "-2.5");
        assert_eq!(format_g(123_456_789.0, 9), "123456789");
        assert_eq!(format_g(1_234_567_891.0, 9), "1.23456789e+09");
    }

    fn b10c128() -> std::path::PathBuf {
        std::path::Path::new(env!("CARGO_MANIFEST_DIR"))
            .join("../../reference/model/kata1-b10c128-s1141046784-d204142634.txt.gz")
    }

    fn contains(bytes: &[u8], s: &str) -> bool {
        bytes.windows(s.len()).any(|w| w == s.as_bytes())
    }

    #[test]
    fn writes_a_masked_graph_with_its_outputs_and_metadata() {
        let p = OnnxParams {
            x_len: 19,
            y_len: 19,
            require_exact_nn_len: false,
            transformer_nhwc: true,
            scale8: false,
        };
        let m = export(&b10c128(), &p).unwrap();
        // ir_version 9 comes first, as protobuf writes field 1 first.
        assert_eq!(m.bytes[..2], [0x08, 9]);
        for name in [
            "OutputPolicyPass",
            "OutputPolicy",
            "OutputValue",
            "OutputScoreValue",
            "OutputOwnership",
            "katago.build.transformerNHWC",
            "/gpmaskshift",
        ] {
            assert!(contains(&m.bytes, name), "{name}");
        }
        // A convnet has no NHWC region, whatever was asked.
        assert!(!contains(&m.bytes, "tonhwc"));
        assert_eq!(m.rms_norm_node_names, ["InputMask/mean"]);
        assert_eq!(
            m.trunk_tip_and_head_node_names.last().map(String::as_str),
            Some("OutputOwnership/out")
        );
        assert_eq!(export(&b10c128(), &p).unwrap().bytes, m.bytes);
    }

    /// The mask nodes named for fp16 are the trunk's, each a node of the graph, and none is one
    /// of those kept in f32.
    #[test]
    fn names_the_mask_nodes_outside_the_f32_nodes() {
        let p = OnnxParams {
            x_len: 19,
            y_len: 19,
            require_exact_nn_len: false,
            transformer_nhwc: true,
            scale8: true,
        };
        let m = export(&b10c128(), &p).unwrap();
        // Two for each of the 10 blocks, one more for each of the 2 with global pooling.
        assert_eq!(m.mask_node_names.len(), 22);
        for name in &m.mask_node_names {
            assert!(contains(&m.bytes, name), "{name}");
            assert!(!m.trunk_tip_and_head_node_names.contains(name), "{name}");
            assert!(!m.rms_norm_node_names.contains(name), "{name}");
        }
        assert!(m.mask_node_names.iter().any(|n| n == "rconv5/gpool/mask"));
        // The heads' masks stay with the f32 nodes.
        let head_mask = "policyhead/p1/mask".to_owned();
        assert!(m.trunk_tip_and_head_node_names.contains(&head_mask));
        assert!(!m.mask_node_names.contains(&head_mask));
    }

    /// A trunk tip normalized over the whole board takes its input masked, unless every board
    /// fills the net.
    #[test]
    fn a_spatial_rms_norm_masks_its_input() {
        use crate::nn::desc::{RmsNormLayerDesc, TrunkTip};
        let mut desc = ModelDesc::load(&b10c128()).unwrap();
        desc.trunk.trunk_tip_activation.activation = crate::nn::desc::Activation::Identity;
        let mut graph = |spatial, require_exact_nn_len| {
            desc.trunk.trunk_tip = TrunkTip::RmsNorm(RmsNormLayerDesc {
                name: "tip".to_owned(),
                num_channels: 128,
                epsilon: 1e-6,
                spatial,
                gamma: vec![1.0; 128],
                beta: vec![0.0; 128],
            });
            let p = OnnxParams {
                x_len: 19,
                y_len: 19,
                require_exact_nn_len,
                transformer_nhwc: false,
                scale8: false,
            };
            build(&desc, "", &p, false).unwrap()
        };
        let masked = graph(true, false);
        assert!(contains(&masked.bytes, "tip/inmask"));
        assert!(!contains(&masked.bytes, "tip/sqmask"));
        // The mask runs in fp32 with the sum, as KataGo's.
        let pinned = |name: &str| masked.rms_norm_node_names.iter().any(|n| n == name);
        assert!(pinned("tip/inmask") && pinned("tip/sq"));
        assert!(!pinned("tip/normed"));
        for (spatial, exact) in [(true, true), (false, false)] {
            assert!(!contains(&graph(spatial, exact).bytes, "tip/inmask"));
        }
    }

    #[test]
    fn writes_an_exact_graph_without_masking() {
        let p = OnnxParams {
            x_len: 19,
            y_len: 19,
            require_exact_nn_len: true,
            transformer_nhwc: false,
            scale8: false,
        };
        let m = export(&b10c128(), &p).unwrap();
        assert!(m.rms_norm_node_names.is_empty());
        assert!(m.mask_node_names.is_empty());
        assert!(!contains(&m.bytes, "/mask"));
        assert!(!contains(&m.bytes, "InputMask/sum"));
        assert!(contains(&m.bytes, "InputMask/scale"));
    }
}
