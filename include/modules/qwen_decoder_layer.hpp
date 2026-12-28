//////////////////////////////////////////////////////////////////////////////////////
//
// (C) Daniel Strano and the Qrack contributors 2026. All rights reserved.
//
// Weed is for minimalist AI/ML inference and backprogation in the style of
// Qrack.
//
// Licensed under the GNU Lesser General Public License V3.
// See LICENSE.md in the project root or
// https://www.gnu.org/licenses/lgpl-3.0.en.html for details.

#pragma once

#include "enums/activation_function_type.hpp"
#include "modules/gated_delta_net.hpp"
#include "modules/multihead_attention.hpp"
#include "modules/rms_norm.hpp"
#include "modules/rope.hpp"
#include "modules/swiglu.hpp"

namespace Weed {
/**
 * Qwen-style model decoder layer (contributed by Anthropic Claude)
 */
struct QwenDecoderLayer : public Module {
  tcapint d_model;
  tcapint num_heads;
  tcapint num_kv_heads;
  MultiHeadAttentionPtr self_attn;
  // In place of self_attn, for most layers of Qwen3.5 and later
  GatedDeltaNetPtr linear_attn;
  ModulePtr mlp; // SwiGLU, or MixtureOfExperts
  RMSNormPtr input_layernorm;
  RMSNormPtr post_attention_layernorm;

  std::vector<ParameterPtr> param_vector;

  QwenDecoderLayer() : Module(QWEN_DECODER_LAYER_T) {}
  QwenDecoderLayer(const tcapint &d_model_, const tcapint &num_heads_,
                   const tcapint &num_kv_heads_, const tcapint &d_ff_,
                   const tcapint &max_seq_len = 2048U,
                   const real1_f &rope_base = 10000.0f,
                   const real1_f &eps = 1e-6f, const int64_t &did = -1)
      : Module(QWEN_DECODER_LAYER_T), d_model(d_model_), num_heads(num_heads_),
        num_kv_heads(num_kv_heads_) {
    const tcapint head_dim = d_model_ / num_heads_;
    RoPEPtr rope = std::make_shared<RoPE>(head_dim, max_seq_len, rope_base);
    self_attn = std::make_shared<MultiHeadAttention>(
        d_model_, num_heads_, num_kv_heads_, head_dim, DEFAULT_DEVICE, rope,
        ZERO_R1, did);
    mlp = std::make_shared<SwiGLU>(d_model_, d_ff_);
    input_layernorm = std::make_shared<RMSNorm>(d_model_, -1);
    post_attention_layernorm = std::make_shared<RMSNorm>(d_model_, -1);
    _register_params();
  }

  /**
   * The part that combines tokens: either self_attn or linear_attn
   */
  ModulePtr mixer() const {
    return linear_attn ? ModulePtr(linear_attn) : ModulePtr(self_attn);
  }

  void _register_params() {
    param_vector.clear();
    auto p = mixer()->parameters();
    auto m = mlp->parameters();
    auto w1 = input_layernorm->parameters();
    auto w2 = post_attention_layernorm->parameters();
    param_vector.insert(param_vector.end(), p.begin(), p.end());
    param_vector.insert(param_vector.end(), m.begin(), m.end());
    param_vector.insert(param_vector.end(), w1.begin(), w1.end());
    param_vector.insert(param_vector.end(), w2.begin(), w2.end());
  }

  void train() override {
    mixer()->train();
    mlp->train();
    input_layernorm->train();
    post_attention_layernorm->train();
    for (auto &p : param_vector) {
      p->train();
    }
  }
  void eval() override {
    mixer()->eval();
    mlp->eval();
    input_layernorm->eval();
    post_attention_layernorm->eval();
    for (auto &p : param_vector) {
      p->eval();
    }
  }

  void migrate_cpu() override {
    mixer()->migrate_cpu();
    mlp->migrate_cpu();
    input_layernorm->migrate_cpu();
    post_attention_layernorm->migrate_cpu();
  }
  void migrate_gpu() override {
    mixer()->migrate_gpu();
    mlp->migrate_gpu();
    input_layernorm->migrate_gpu();
    post_attention_layernorm->migrate_gpu();
  }

  void set_max_kv_seq_len(tcapint m) override {
    mixer()->set_max_kv_seq_len(m);
  }
  void set_kv_rotation(RotationType t, uint64_t seed) override {
    mixer()->set_kv_rotation(t, seed);
  }

  void convert_weights(WeightFormat &f) override {
    mixer()->convert_weights(f);
    mlp->convert_weights(f);
    _register_params();
  }

  void reset_cache() override { mixer()->reset_cache(); }

  tcapint get_kv_cache_len() const override {
    return mixer()->get_kv_cache_len();
  }

  std::vector<ParameterPtr> parameters() override { return param_vector; }

  TensorPtr forward(const TensorPtr x) override {
    // Pre-norm + attention + residual
    TensorPtr residual = x;
    TensorPtr h = mixer()->forward(input_layernorm->forward(x));
    h = dense_add(h, residual);

    // Pre-norm + FFN + residual
    residual = h;
    h = mlp->forward(post_attention_layernorm->forward(h));

    return dense_add(h, residual);
  }

  void save(std::ostream &os) const override;
};
typedef std::shared_ptr<QwenDecoderLayer> QwenDecoderLayerPtr;
} // namespace Weed
