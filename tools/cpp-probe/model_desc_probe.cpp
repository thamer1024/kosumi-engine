// Loads a model with KataGo 1.18.1's ModelDesc::loadFromFileMaybeGZipped (which also applies
// transformToReduceActivations) and prints one JSON line per layer, in file order, with its
// sizes and an FNV-1a hash of the bit patterns of its weights after loading.
//
// Usage: model_desc_probe MODEL_FILE
// On a load error, prints {"error": message}.
#include "core/global.h"
#include "neuralnet/desc.h"
#include "external/nlohmann_json/json.hpp"

#include <cstring>
#include <iostream>

using json = nlohmann::json;

static std::string hashFloats(const std::vector<float>& v) {
  uint64_t h = 0xcbf29ce484222325ULL;
  for(float f : v) {
    uint32_t bits;
    std::memcpy(&bits, &f, 4);
    for(int i = 0; i < 4; i++) {
      h ^= (bits >> (8 * i)) & 0xFF;
      h *= 0x100000001b3ULL;
    }
  }
  return Global::uint64ToHexString(h);
}

static void out(const json& j) { std::cout << j.dump() << std::endl; }

static void conv(const ConvLayerDesc& d) {
  out({{"kind", "conv"}, {"name", d.name},
       {"dims", {d.convYSize, d.convXSize, d.inChannels, d.outChannels, d.dilationY, d.dilationX}},
       {"w", hashFloats(d.weights)}});
}
static void bn(const BatchNormLayerDesc& d) {
  out({{"kind", "bn"}, {"name", d.name}, {"dims", {d.numChannels}}, {"epsilon", d.epsilon},
       {"hasScale", d.hasScale}, {"hasBias", d.hasBias},
       {"mean", hashFloats(d.mean)}, {"variance", hashFloats(d.variance)},
       {"scale", hashFloats(d.scale)}, {"bias", hashFloats(d.bias)},
       {"mergedScale", hashFloats(d.mergedScale)}, {"mergedBias", hashFloats(d.mergedBias)}});
}
static void act(const ActivationLayerDesc& d) {
  out({{"kind", "act"}, {"name", d.name}, {"activation", d.activation}});
}
static void matmul(const MatMulLayerDesc& d) {
  out({{"kind", "matmul"}, {"name", d.name}, {"dims", {d.inChannels, d.outChannels}}, {"w", hashFloats(d.weights)}});
}
static void matbias(const MatBiasLayerDesc& d) {
  out({{"kind", "matbias"}, {"name", d.name}, {"dims", {d.numChannels}}, {"w", hashFloats(d.weights)}});
}

static void trmsnorm(const TransformerRMSNormDesc& d) {
  out({{"kind", "transformer_rmsnorm"}, {"name", d.name}, {"dims", {d.numChannels}}, {"epsilon", d.epsilon},
       {"w", hashFloats(d.weight)}});
}
static void rmsnorm(const RMSNormLayerDesc& d) {
  out({{"kind", "rmsnorm"}, {"name", d.name}, {"dims", {d.numChannels}}, {"epsilon", d.epsilon},
       {"spatial", d.spatial}, {"gamma", hashFloats(d.gamma)}, {"beta", hashFloats(d.beta)}});
}

static void blocks(const std::vector<std::pair<int, unique_ptr_void>>& bs) {
  for(const auto& b : bs) {
    if(b.first == ORDINARY_BLOCK_KIND) {
      const ResidualBlockDesc& d = *(const ResidualBlockDesc*)b.second.get();
      out({{"kind", "ordinary_block"}, {"name", d.name}});
      bn(d.preBN); act(d.preActivation); conv(d.regularConv); bn(d.midBN); act(d.midActivation); conv(d.finalConv);
    }
    else if(b.first == GLOBAL_POOLING_BLOCK_KIND) {
      const GlobalPoolingResidualBlockDesc& d = *(const GlobalPoolingResidualBlockDesc*)b.second.get();
      out({{"kind", "gpool_block"}, {"name", d.name}});
      bn(d.preBN); act(d.preActivation); conv(d.regularConv); conv(d.gpoolConv); bn(d.gpoolBN);
      act(d.gpoolActivation); matmul(d.gpoolToBiasMul); bn(d.midBN); act(d.midActivation); conv(d.finalConv);
    }
    else if(b.first == NESTED_BOTTLENECK_BLOCK_KIND) {
      const NestedBottleneckResidualBlockDesc& d = *(const NestedBottleneckResidualBlockDesc*)b.second.get();
      out({{"kind", "nested_bottleneck_block"}, {"name", d.name}, {"dims", {d.numBlocks}}});
      bn(d.preBN); act(d.preActivation); conv(d.preConv);
      blocks(d.blocks);
      bn(d.postBN); act(d.postActivation); conv(d.postConv);
    }
    else if(b.first == TRANSFORMER_ATTENTION_BLOCK_KIND) {
      const TransformerAttentionDesc& d = *(const TransformerAttentionDesc*)b.second.get();
      out({{"kind", "transformer_attention_block"}, {"name", d.name},
           {"dims", {d.numHeads, d.numKVHeads, d.qHeadDim, d.vHeadDim}},
           {"rope", {d.useRope, d.learnableRope, d.ropeNumKVHeads, d.ropeNumPairs}},
           {"ropeTheta", d.ropeTheta}, {"ropeFreqs", hashFloats(d.ropeFreqs)}});
      trmsnorm(d.preLN); matmul(d.qProj); matmul(d.kProj); matmul(d.vProj); matmul(d.outProj);
    }
    else if(b.first == TRANSFORMER_FFN_BLOCK_KIND) {
      const TransformerFFNDesc& d = *(const TransformerFFNDesc*)b.second.get();
      out({{"kind", "transformer_ffn_block"}, {"name", d.name},
           {"dims", {d.numChannels, d.ffnChannels}}, {"swiglu", d.useSwiGLU}});
      trmsnorm(d.preLN); matmul(d.linear1);
      if(d.useSwiGLU)
        matmul(d.linearGate);
      matmul(d.linear2);
    }
    else
      out({{"kind", "other_block"}, {"dims", {b.first}}});
  }
}

int main(int argc, const char* argv[]) {
  if(argc != 2) {
    std::cerr << "Usage: model_desc_probe MODEL_FILE" << std::endl;
    return 2;
  }
  ModelDesc m;
  try {
    ModelDesc::loadFromFileMaybeGZipped(argv[1], m, "");
  }
  catch(const StringError& e) {
    out({{"error", e.what()}});
    return 0;
  }
  const ModelPostProcessParams& p = m.postProcessParams;
  out({{"kind", "model"}, {"name", m.name}, {"version", m.modelVersion},
       {"dims", {m.numInputChannels, m.numInputGlobalChannels, m.numInputMetaChannels, m.numPolicyChannels,
                 m.numValueChannels, m.numScoreValueChannels, m.numOwnershipChannels, m.metaEncoderVersion}},
       {"prefer", {m.preferPassAliveUnderSuicideRules, m.preferExcludeTerritoryAdjacentToAtari}},
       {"post", {p.tdScoreMultiplier, p.scoreMeanMultiplier, p.scoreStdevMultiplier, p.leadMultiplier,
                 p.varianceTimeMultiplier, p.shorttermValueErrorMultiplier, p.shorttermScoreErrorMultiplier}}});
  const TrunkDesc& t = m.trunk;
  out({{"kind", "trunk"}, {"name", t.name},
       {"dims", {t.numBlocks, t.trunkNumChannels, t.midNumChannels, t.regularNumChannels, t.gpoolNumChannels}}});
  conv(t.initialConv);
  matmul(t.initialMatMul);
  if(t.metaEncoderVersion > 0) {
    const SGFMetadataEncoderDesc& e = t.sgfMetadataEncoder;
    out({{"kind", "sgf_metadata_encoder"}, {"name", e.name}, {"dims", {e.metaEncoderVersion, e.numInputMetaChannels}}});
    matmul(e.mul1); matbias(e.bias1); act(e.act1); matmul(e.mul2); matbias(e.bias2); act(e.act2); matmul(e.mul3);
  }
  blocks(t.blocks);
  if(t.trunkNormKind == TRUNK_NORM_KIND_STANDARD)
    bn(t.trunkTipBN);
  else
    rmsnorm(t.trunkTipRMSNorm);
  act(t.trunkTipActivation);
  const PolicyHeadDesc& ph = m.policyHead;
  out({{"kind", "policy_head"}, {"name", ph.name}, {"dims", {ph.policyOutChannels}}});
  conv(ph.p1Conv); conv(ph.g1Conv); bn(ph.g1BN); act(ph.g1Activation); matmul(ph.gpoolToBiasMul);
  bn(ph.p1BN); act(ph.p1Activation); conv(ph.p2Conv); matmul(ph.gpoolToPassMul);
  if(m.modelVersion >= 15) {
    matbias(ph.gpoolToPassBias); act(ph.passActivation); matmul(ph.gpoolToPassMul2);
  }
  const ValueHeadDesc& vh = m.valueHead;
  out({{"kind", "value_head"}, {"name", vh.name}});
  conv(vh.v1Conv); bn(vh.v1BN); act(vh.v1Activation); matmul(vh.v2Mul); matbias(vh.v2Bias); act(vh.v2Activation);
  matmul(vh.v3Mul); matbias(vh.v3Bias); matmul(vh.sv3Mul); matbias(vh.sv3Bias); conv(vh.vOwnershipConv);
  return 0;
}
