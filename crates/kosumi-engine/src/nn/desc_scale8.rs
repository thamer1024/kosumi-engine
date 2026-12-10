//! Scale 8: every activation of the net divided by 8, so that fp16 keeps them in range, with
//! each layer changed to compute the same thing in that space. KataGo 1.18.1
//! `cpp/neuralnet/desc.cpp` `applyScale8ToReduceActivations`, which its TensorRT backend
//! applies to a model before building it.

use super::{
    Activation, ActivationLayerDesc, BatchNormLayerDesc, Block, FOLDED_EPSILON, MatBiasLayerDesc,
    ModelDesc, ModelError, PolicyHeadDesc, Result, TrunkDesc, TrunkTip, ValueHeadDesc,
};

/// The factor each activation is scaled by.
const SCALE: f32 = 0.125;

impl BatchNormLayerDesc {
    /// KataGo `BatchNormLayerDesc::applyScale8ToReduceActivations`.
    fn apply_scale8(&mut self) {
        self.epsilon = FOLDED_EPSILON;
        for c in 0..self.merged_bias.len() {
            self.merged_bias[c] *= SCALE;
            self.mean[c] = 0.0;
            self.variance[c] = 1.0 - self.epsilon;
            self.scale[c] = self.merged_scale[c];
            self.bias[c] = self.merged_bias[c];
        }
    }
}

impl ActivationLayerDesc {
    /// KataGo `ActivationLayerDesc::applyScale8ToReduceActivations`: `g(x) = f(8x) / 8`,
    /// which is `f` itself for the identity and ReLU.
    fn apply_scale8(&mut self) -> Result<()> {
        match self.activation {
            Activation::Identity | Activation::Relu => Ok(()),
            Activation::Mish => {
                self.activation = Activation::MishScale8;
                Ok(())
            }
            Activation::Silu => Err(ModelError(
                "applyScale8ToReduceActivations not supported for ACTIVATION_SILU".to_owned(),
            )),
            Activation::MishScale8 => Err(ModelError(
                "Cannot applyScale8ToReduceActivations twice, already applied".to_owned(),
            )),
        }
    }
}

impl MatBiasLayerDesc {
    /// KataGo `MatBiasLayerDesc::applyScale8ToReduceActivations`.
    fn apply_scale8(&mut self) {
        self.weights.iter_mut().for_each(|w| *w *= SCALE);
    }
}

fn blocks_apply_scale8(blocks: &mut [Block]) -> Result<()> {
    for block in blocks {
        match block {
            Block::Ordinary(rb) => {
                rb.pre_bn.apply_scale8();
                rb.pre_activation.apply_scale8()?;
                rb.mid_bn.apply_scale8();
                rb.mid_activation.apply_scale8()?;
            }
            Block::GlobalPooling(gb) => {
                gb.pre_bn.apply_scale8();
                gb.pre_activation.apply_scale8()?;
                gb.gpool_bn.apply_scale8();
                gb.gpool_activation.apply_scale8()?;
                gb.mid_bn.apply_scale8();
                gb.mid_activation.apply_scale8()?;
            }
            Block::NestedBottleneck(nb) => {
                nb.pre_bn.apply_scale8();
                nb.pre_activation.apply_scale8()?;
                blocks_apply_scale8(&mut nb.blocks)?;
                nb.post_bn.apply_scale8();
                nb.post_activation.apply_scale8()?;
            }
            Block::TransformerAttention(_) | Block::TransformerFfn(_) => {
                return Err(ModelError(
                    "applyScale8ToReduceActivations called on block stack containing transformer blocks"
                        .to_owned(),
                ));
            }
        }
    }
    Ok(())
}

impl TrunkDesc {
    /// KataGo `TrunkDesc::applyScale8ToReduceActivations`.
    fn apply_scale8(&mut self) -> Result<()> {
        let factors = vec![SCALE; usize::try_from(self.trunk_num_channels).unwrap_or(0)];
        self.initial_conv.scale_output_channels(&factors);
        self.initial_mat_mul.scale_output_channels(&factors);
        if let Some(encoder) = &mut self.sgf_metadata_encoder {
            encoder.mul3.scale_output_channels(&factors);
        }
        if let TrunkTip::BatchNorm(bn) = &mut self.trunk_tip {
            bn.apply_scale8();
        }
        self.trunk_tip_activation.apply_scale8()?;
        blocks_apply_scale8(&mut self.blocks)
    }
}

impl PolicyHeadDesc {
    /// KataGo `PolicyHeadDesc::applyScale8ToReduceActivations`.
    fn apply_scale8(&mut self) -> Result<()> {
        self.g1_bn.apply_scale8();
        self.g1_activation.apply_scale8()?;
        self.p1_bn.apply_scale8();
        self.p1_activation.apply_scale8()?;
        if let Some(bias) = &mut self.gpool_to_pass_bias {
            bias.apply_scale8();
        }
        if let Some(act) = &mut self.pass_activation {
            act.apply_scale8()?;
        }
        Ok(())
    }
}

impl ValueHeadDesc {
    /// KataGo `ValueHeadDesc::applyScale8ToReduceActivations`.
    fn apply_scale8(&mut self) -> Result<()> {
        self.v1_bn.apply_scale8();
        self.v1_activation.apply_scale8()?;
        self.v2_bias.apply_scale8();
        self.v2_activation.apply_scale8()?;
        self.v3_bias.apply_scale8();
        self.sv3_bias.apply_scale8();
        Ok(())
    }
}

fn has_transformer(blocks: &[Block]) -> bool {
    blocks.iter().any(|b| match b {
        Block::TransformerAttention(_) | Block::TransformerFfn(_) => true,
        Block::NestedBottleneck(nb) => has_transformer(&nb.blocks),
        _ => false,
    })
}

impl ModelDesc {
    /// Scales the net's activations by 1/8 and its outputs' decoding by 8, where that keeps
    /// the net the same: not with an RMS norm at the trunk's tip, SiLU there, or transformer
    /// blocks. Returns whether it was applied. KataGo
    /// `ModelDesc::applyScale8ToReduceActivations`.
    ///
    /// # Errors
    ///
    /// A layer KataGo cannot scale, such as SiLU in a head, with KataGo's message.
    pub(crate) fn apply_scale8_to_reduce_activations(&mut self) -> Result<bool> {
        if !matches!(self.trunk.trunk_tip, TrunkTip::BatchNorm(_))
            || self.trunk.trunk_tip_activation.activation == Activation::Silu
            || has_transformer(&self.trunk.blocks)
        {
            return Ok(false);
        }
        self.trunk.apply_scale8()?;
        self.policy_head.apply_scale8()?;
        self.value_head.apply_scale8()?;
        self.post_process_params.output_scale_multiplier *= 8.0;
        Ok(true)
    }
}

#[cfg(test)]
mod tests {
    use super::super::super::backend::NetInput;
    use super::super::super::compute::{Network, WeightPrecision};
    use super::*;

    fn load(file: &str) -> ModelDesc {
        let root = std::path::Path::new(env!("CARGO_MANIFEST_DIR")).join("../../reference/model");
        ModelDesc::load(&root.join(file)).unwrap()
    }

    /// Made-up inputs: a 13 × 13 board in a 19 × 19 net.
    fn outputs(desc: &ModelDesc) -> Vec<f32> {
        let (n, c, g) = (19, 22, 19);
        let mut spatial = vec![0.0; n * n * c];
        for y in 0..13 {
            for x in 0..13 {
                let at = (y * n + x) * c;
                spatial[at] = 1.0;
                for ch in 1..c {
                    spatial[at + ch] = f32::from(u8::from((x * 3 + y * 5 + ch * 7) % 4 == 0));
                }
            }
        }
        let global: Vec<f32> = (0..g).map(|i| f32::from(u8::from(i % 3 == 0))).collect();
        let net = Network::new(desc, WeightPrecision::F32).unwrap();
        let o = net.apply(&NetInput {
            batch: 1,
            x_len: n,
            y_len: n,
            spatial: &spatial,
            global: &global,
            meta: None,
        });
        [o.policy, o.policy_pass, o.value, o.score_value, o.ownership].concat()
    }

    #[test]
    fn scale8_divides_the_outputs_by_8() {
        let desc = load("kata1-b10c128-s1141046784-d204142634.txt.gz");
        let mut scaled = desc.clone();
        assert!(scaled.apply_scale8_to_reduce_activations().unwrap());
        assert!((scaled.post_process_params.output_scale_multiplier - 8.0).abs() < 1e-6);
        let (want, got) = (outputs(&desc), outputs(&scaled));
        let worst = want
            .iter()
            .zip(&got)
            .map(|(w, g)| (w - 8.0 * g).abs())
            .fold(0.0, f32::max);
        assert!(worst < 1e-3, "{worst}");
    }

    #[test]
    fn scale8_leaves_transformers_alone() {
        let mut desc = load("kata1-tf3-b11c768-s11003M-d5973M-7gres.bin.gz");
        let before = desc.clone();
        assert!(!desc.apply_scale8_to_reduce_activations().unwrap());
        assert_eq!(desc, before);
    }
}
