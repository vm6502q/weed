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
#include "modules/layernorm.hpp"
#include "modules/linear.hpp"
#include "modules/module.hpp"
#include "modules/multihead_attention.hpp"

namespace Weed {
/**
 * Single layer of a transformer model, which can be composed with Sequential to
 * build deep transformers
 */
struct TransformerEncoderLayer : public Module {
  tcapint d_model;
  tcapint d_ff;
  tcapint num_heads;

  MultiHeadAttentionPtr self_attn;

  LinearPtr ff1;
  LinearPtr ff2;

  LayerNormPtr norm1;
  LayerNormPtr norm2;

  ModulePtr activation;

  std::vector<ParameterPtr> param_vector;

  TransformerEncoderLayer() : Module(TRANSFORMER_ENCODER_LAYER_T) {}
  TransformerEncoderLayer(const tcapint &d_model_, const tcapint &num_heads_,
                          const tcapint &d_ff_,
                          const DeviceTag &dtag = DEFAULT_DEVICE,
                          const ActivationFunctionType &afn = GELU_FN,
                          const int64_t &did = -1);

  /**
   * (Re-)collect the trainable parameters, after construction or load
   */
  void _register_params() {
    param_vector = self_attn->parameters();
    auto add = [&](const std::vector<ParameterPtr> &q) {
      param_vector.insert(param_vector.end(), q.begin(), q.end());
    };
    add(ff1->parameters());
    add(ff2->parameters());
    add(norm1->parameters());
    add(norm2->parameters());
    add(activation->parameters());
  }

  std::vector<ParameterPtr> parameters() override { return param_vector; }

  void train() override {
    self_attn->train();
    ff1->train();
    ff2->train();
    norm1->train();
    norm2->train();
    activation->train();
  }
  void eval() override {
    self_attn->eval();
    ff1->eval();
    ff2->eval();
    norm1->eval();
    norm2->eval();
    activation->eval();
  }

  void migrate_cpu() override {
    self_attn->migrate_cpu();
    ff1->migrate_cpu();
    ff2->migrate_cpu();
    norm1->migrate_cpu();
    norm2->migrate_cpu();
    activation->migrate_cpu();
  }
  void migrate_gpu() override {
    self_attn->migrate_gpu();
    ff1->migrate_gpu();
    ff2->migrate_gpu();
    norm1->migrate_gpu();
    norm2->migrate_gpu();
    activation->migrate_gpu();
  }

  void set_max_kv_seq_len(tcapint m) override {
    self_attn->set_max_kv_seq_len(m);
  }
  void set_kv_rotation(RotationType t, uint64_t seed) override {
    self_attn->set_kv_rotation(t, seed);
  }

  void convert_weights(WeightFormat &f) override {
    self_attn->convert_weights(f);
    convert_linear(ff1, f);
    convert_linear(ff2, f);
    _register_params();
  }

  void reset_cache() override { self_attn->reset_cache(); }

  tcapint get_kv_cache_len() const override {
    return self_attn->get_kv_cache_len();
  }

  TensorPtr forward(const TensorPtr x) override;

  void save(std::ostream &) const override;
};
typedef std::shared_ptr<TransformerEncoderLayer> TransformerEncoderLayerPtr;
} // namespace Weed
