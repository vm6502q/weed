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

#include "modules/linear.hpp"

namespace Weed {
/**
 * Gated delta net: the linear attention of Qwen3.5 and later
 *
 * Instead of keeping every key and value, each head keeps one matrix, S, of
 * fixed size. For a token with (normalized) query q, key k, and value v, a
 * decay a, and a learning rate b, both in (0, 1):
 *
 *     S = a * S
 *     S = S + b * k (v - k S)      (the "delta rule": store only what is new)
 *     output = q S
 *
 * So, the time and memory for each token don't depend on how many came before.
 * Queries, keys, and values first go through a short, causal convolution.
 *
 * In training mode, every call starts a new sequence.
 */
struct GatedDeltaNet : public Module {
  tcapint d_model;
  // Every key head serves (num_value_heads / num_key_heads) value heads.
  tcapint num_key_heads;
  tcapint num_value_heads;
  tcapint key_dim;   // of each head
  tcapint value_dim; // of each head
  tcapint conv_size;
  real1_f eps;
  bool use_cache = true;

  LinearPtr W_qkv; // queries, then keys, then values, each one head at a time
  LinearPtr W_gate;
  LinearPtr W_beta;
  LinearPtr W_alpha;
  LinearPtr W_o;
  ParameterPtr conv;       // [conv_size, features of W_qkv]
  ParameterPtr alpha_bias; // [num_value_heads]
  ParameterPtr alpha_log;  // [num_value_heads]
  ParameterPtr norm;       // [value_dim]

  // State after "cache_len" tokens
  tcapint cache_len = 0U;
  tcapint cache_batch = 0U;
  // The last (conv_size - 1) rows of W_qkv output, for each sequence
  std::vector<real1> conv_state;
  // Row-major [batch, num_value_heads, key_dim, value_dim]
  std::vector<real1> memory;

  GatedDeltaNet() : Module(GATED_DELTA_NET_T) {}
  GatedDeltaNet(const tcapint &d_model_, const tcapint &num_key_heads_,
                const tcapint &num_value_heads_, const tcapint &key_dim_,
                const tcapint &value_dim_, const tcapint &conv_size_ = 4U,
                const real1_f &eps_ = 1e-6f);

  tcapint qkv_features() const {
    return 2U * num_key_heads * key_dim + num_value_heads * value_dim;
  }

  /**
   * Is the output gate a sigmoid (like for Qwen4), rather than SiLU?
   */
  bool is_sigmoid_gate() const { return mtype == GATED_DELTA_NET_SIGMOID_T; }
  void set_sigmoid_gate(const bool &s) {
    mtype = s ? GATED_DELTA_NET_SIGMOID_T : GATED_DELTA_NET_T;
  }

  std::vector<ParameterPtr> parameters() override;
  void train() override;
  void eval() override;
  void migrate_cpu() override;
  void migrate_gpu() override;
  void convert_weights(WeightFormat &f) override;

  void reset_cache() override {
    cache_len = 0U;
    cache_batch = 0U;
    conv_state.clear();
    memory.clear();
  }
  tcapint get_kv_cache_len() const override { return cache_len; }

  TensorPtr forward(const TensorPtr x) override;

  void save(std::ostream &os) const override;
  /**
   * Load all that follows the module type
   */
  static ModulePtr load_delta_net(std::istream &is);

private:
  void check() const;
  TensorPtr forward_train(const TensorPtr &x);
};
typedef std::shared_ptr<GatedDeltaNet> GatedDeltaNetPtr;
} // namespace Weed
