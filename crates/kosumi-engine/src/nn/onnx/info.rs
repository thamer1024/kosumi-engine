//! The model's size for the `katago.info.arch.` metadata. KataGo 1.18.1
//! `cpp/neuralnet/desc.cpp` `getSpatialConvDepth` and `getNumParameters`.

use super::super::desc::{
    BatchNormLayerDesc, Block, ConvLayerDesc, MatBiasLayerDesc, MatMulLayerDesc, ModelDesc, Rope,
    TransformerRmsNormDesc, TrunkDesc, TrunkTip,
};

/// Each transformer block counts as 2, as KataGo counts it for a rough size.
const TRANSFORMER_DEPTH: f64 = 2.0;

fn conv_depth(c: &ConvLayerDesc) -> f64 {
    f64::from(c.conv_y_size + c.conv_x_size - 2) / 4.0
}

fn blocks_depth(blocks: &[Block]) -> f64 {
    blocks
        .iter()
        .map(|b| match b {
            Block::Ordinary(rb) => conv_depth(&rb.regular_conv) + conv_depth(&rb.final_conv),
            Block::GlobalPooling(gb) => conv_depth(&gb.regular_conv) + conv_depth(&gb.final_conv),
            Block::NestedBottleneck(nb) => {
                conv_depth(&nb.pre_conv) + blocks_depth(&nb.blocks) + conv_depth(&nb.post_conv)
            }
            Block::TransformerAttention(_) | Block::TransformerFfn(_) => TRANSFORMER_DEPTH,
        })
        .sum()
}

/// KataGo `TrunkDesc::getSpatialConvDepth`.
pub(super) fn trunk_spatial_conv_depth(t: &TrunkDesc) -> f64 {
    conv_depth(&t.initial_conv) + blocks_depth(&t.blocks)
}

fn n(len: usize) -> i64 {
    i64::try_from(len).unwrap_or(i64::MAX)
}

fn conv(c: &ConvLayerDesc) -> i64 {
    n(c.weights.len())
}

fn mat(m: &MatMulLayerDesc) -> i64 {
    n(m.weights.len())
}

fn bias(m: &MatBiasLayerDesc) -> i64 {
    n(m.weights.len())
}

/// The learned scale and bias, not the running statistics.
fn bn(b: &BatchNormLayerDesc) -> i64 {
    let c = i64::from(b.num_channels);
    (if b.has_scale { c } else { 0 }) + if b.has_bias { c } else { 0 }
}

fn ln(l: &TransformerRmsNormDesc) -> i64 {
    n(l.weight.len())
}

fn blocks(bs: &[Block]) -> i64 {
    bs.iter()
        .map(|b| match b {
            Block::Ordinary(rb) => {
                bn(&rb.pre_bn) + conv(&rb.regular_conv) + bn(&rb.mid_bn) + conv(&rb.final_conv)
            }
            Block::GlobalPooling(gb) => {
                bn(&gb.pre_bn)
                    + conv(&gb.regular_conv)
                    + conv(&gb.gpool_conv)
                    + bn(&gb.gpool_bn)
                    + mat(&gb.gpool_to_bias_mul)
                    + bn(&gb.mid_bn)
                    + conv(&gb.final_conv)
            }
            Block::NestedBottleneck(nb) => {
                bn(&nb.pre_bn)
                    + conv(&nb.pre_conv)
                    + blocks(&nb.blocks)
                    + bn(&nb.post_bn)
                    + conv(&nb.post_conv)
            }
            Block::TransformerAttention(a) => {
                let freqs = match &a.rope {
                    Rope::Learnable(f) => n(f.len()),
                    Rope::None | Rope::Fixed(_) => 0,
                };
                ln(&a.pre_ln)
                    + mat(&a.q_proj)
                    + mat(&a.k_proj)
                    + mat(&a.v_proj)
                    + mat(&a.out_proj)
                    + freqs
            }
            Block::TransformerFfn(f) => {
                ln(&f.pre_ln)
                    + mat(&f.linear1)
                    + f.linear_gate.as_ref().map_or(0, mat)
                    + mat(&f.linear2)
            }
        })
        .sum()
}

/// KataGo `ModelDesc::getNumParameters`.
pub(super) fn num_parameters(d: &ModelDesc) -> i64 {
    let t = &d.trunk;
    let encoder = t.sgf_metadata_encoder.as_ref().map_or(0, |e| {
        mat(&e.mul1) + bias(&e.bias1) + mat(&e.mul2) + bias(&e.bias2) + mat(&e.mul3)
    });
    let tip = match &t.trunk_tip {
        TrunkTip::BatchNorm(b) => bn(b),
        TrunkTip::RmsNorm(r) => n(r.gamma.len() + r.beta.len()),
    };
    let trunk = conv(&t.initial_conv) + mat(&t.initial_mat_mul) + encoder + blocks(&t.blocks) + tip;
    let p = &d.policy_head;
    let policy = conv(&p.p1_conv)
        + conv(&p.g1_conv)
        + bn(&p.g1_bn)
        + mat(&p.gpool_to_bias_mul)
        + bn(&p.p1_bn)
        + conv(&p.p2_conv)
        + mat(&p.gpool_to_pass_mul)
        + p.gpool_to_pass_bias.as_ref().map_or(0, bias)
        + p.gpool_to_pass_mul2.as_ref().map_or(0, mat);
    let v = &d.value_head;
    let value = conv(&v.v1_conv)
        + bn(&v.v1_bn)
        + mat(&v.v2_mul)
        + bias(&v.v2_bias)
        + mat(&v.v3_mul)
        + bias(&v.v3_bias)
        + mat(&v.sv3_mul)
        + bias(&v.sv3_bias)
        + conv(&v.v_ownership_conv);
    trunk + policy + value
}
