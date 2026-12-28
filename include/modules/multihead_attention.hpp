//////////////////////////////////////////////////////////////////////////////////////
//
// (C) Daniel Strano and the Qrack contributors 2026. All rights reserved.
//
// Weed is for minimalist AI/ML inference and backprogation in the style of
// Qrack.
//
// KV cache quantization based on TurboQuant (Zandieh et al., arXiv:2504.19874),
// Apache 2.0 open-source implementation by TheTom
// (github.com/TheTom/turboquant_plus), and (Anthropic) Claude.
//
// Licensed under the GNU Lesser General Public License V3.
// See LICENSE.md in the project root or
// https://www.gnu.org/licenses/lgpl-3.0.en.html for details.

#pragma once

#include "modules/linear.hpp"
#include "modules/rms_norm.hpp"
#include "modules/rope.hpp"
#include "modules/token_indexer.hpp"

namespace Weed {
/**
 * TurboQuant-style vector quantization of keys or values, which must already be
 * randomly rotated. After the rotation, the coordinates of any one vector are
 * close to normally distributed, but only relative to that vector's own norm,
 * so each row has its own scale, next to "bits" bits per coordinate.
 *
 * Rows are written in order. Each sequence position has one row for each of the
 * "streams" (which are the pairs of batch and head). Two things keep attention
 * accurate at low bit counts:
 *
 * - The keys of a head can share a large common offset. (For Qwen3, it is
 *   around 90% of their energy.) An offset has no effect on attention, but, if
 *   it were quantized, its rounding error would drown out the differences
 *   between keys. So, the average over the first positions is subtracted.
 * - The first EXACT_POSITIONS are not quantized. They supply that average, and
 *   the very first token, on which many heads "park" their attention, is
 *   typically an outlier.
 */
struct QuantizedKVCache {
  static constexpr tcapint EXACT_POSITIONS = 32U;

  std::vector<symint> packed;
  std::vector<real1> scales;  // one for each quantized row
  std::vector<real1> exact;   // the first rows, not quantized
  std::vector<real1> centers; // one row for each stream
  tcapint streams = 0U;
  tcapint d = 0U;
  tcapint exact_rows = 0U;
  int bits = 0;

  int values_per_word() const { return (int)(sizeof(symint) * 8) / bits; }

  void allocate(const tcapint max_positions, const tcapint streams_,
                const tcapint d_, const int bits_);
  void write_row(const tcapint row, const real1 *vals);
  void read_row(const tcapint row, real1 *vals) const;

private:
  void set_centers();
};

/**
 * Attention mechanism used by transformer models
 */
struct MultiHeadAttention : public Module {
  symint d_model;
  symint num_heads;
  symint num_kv_heads;
  symint head_dim;
  real1_f mask_val;

  LinearPtr W_q;
  LinearPtr W_k;
  LinearPtr W_v;
  LinearPtr W_o;

  RoPEPtr rope;

  // Optional norms over head_dim, applied to each query and key head before
  // RoPE (like for Qwen3). Set both or neither, with set_qk_norm().
  RMSNormPtr q_norm;
  RMSNormPtr k_norm;

  // Optional: multiply the output (before W_o) by the sigmoid of this
  // projection (like for Qwen3.5). Set or remove it with set_output_gate().
  LinearPtr W_gate;

  // Optional: attend to only the best matching tokens of a long sequence (like
  // for Qwen4). Set or remove it with set_indexer().
  TokenIndexerPtr indexer;

  // KV cache — either float (kv_quant_bits==0) or quantized
  bool use_kv_cache;
  TensorPtr k_cache;
  TensorPtr v_cache;
  tcapint cache_len = 0U;
  tcapint max_seq_len = 0U;
  tcapint cache_batch = 0U;

  // TurboQuant
  int kv_quant_bits = 0;
  RotationType kv_rotation_type = UNITARY_ROTATION;
  uint64_t kv_rotation_seed = 1U;
  SeededRotation k_rotation;
  SeededRotation v_rotation;
  QuantizedKVCache k_qcache;
  QuantizedKVCache v_qcache;

  std::vector<ParameterPtr> param_vector;

  MultiHeadAttention()
      : Module(MULTIHEAD_ATTENTION_T), d_model(0), num_heads(0),
        num_kv_heads(0), head_dim(0), mask_val(ZERO_R1), use_kv_cache(false),
        cache_len(0U), max_seq_len(0U), kv_quant_bits(0) {}
  MultiHeadAttention(tcapint d_model_, tcapint num_heads_,
                     tcapint num_kv_heads_ = 0, tcapint head_dim_ = 0U,
                     DeviceTag dtag = DEFAULT_DEVICE, RoPEPtr r = nullptr,
                     real1_f mask_val_ = ZERO_R1, const int64_t did = -1,
                     const bool _use_kv_cache = true, int kv_quant_bits_ = 4)
      : Module(MULTIHEAD_ATTENTION_T), d_model(d_model_), num_heads(num_heads_),
        num_kv_heads(num_kv_heads_ ? num_kv_heads_ : num_heads),
        head_dim(!head_dim_ ? d_model_ / num_heads_ : head_dim_),
        mask_val(mask_val_),
        // Q (and the attention output) have num_heads * head_dim features,
        // while (for grouped-query attention) K and V have only
        // num_kv_heads * head_dim.
        W_q(std::make_shared<Linear>(d_model_, num_heads * head_dim, true, true,
                                     DType::REAL, dtag, did)),
        W_k(std::make_shared<Linear>(d_model_, num_kv_heads * head_dim, true,
                                     true, DType::REAL, dtag, did)),
        W_v(std::make_shared<Linear>(d_model_, num_kv_heads * head_dim, true,
                                     true, DType::REAL, dtag, did)),
        W_o(std::make_shared<Linear>(num_heads * head_dim, d_model_, true, true,
                                     DType::REAL, dtag, did)),
        rope(r), use_kv_cache(_use_kv_cache), kv_quant_bits(kv_quant_bits_) {
    if (d_model % num_heads) {
      throw std::invalid_argument("d_model must be divisible by num_heads");
    }
    if (num_heads % num_kv_heads) {
      throw std::invalid_argument(
          "num_heads must be divisible by num_kv_heads");
    }

    _register_params();

    if (mask_val == ZERO_R1) {
#if WEED_FPPOW > 5
      mask_val = -8.988465674e307; // -2^1023
#elif WEED_FPPOW > 4
      mask_val = -1.701411835e38; // -2^127
#else
      mask_val = -65536; // -2^16
#endif
    }
  }

  /**
   * (Re-)collect the trainable parameters, after construction or load
   */
  void _register_params() {
    param_vector = W_q->parameters();
    auto add = [&](const std::vector<ParameterPtr> &q) {
      param_vector.insert(param_vector.end(), q.begin(), q.end());
    };
    add(W_k->parameters());
    add(W_v->parameters());
    add(W_o->parameters());
    if (q_norm) {
      add(q_norm->parameters());
      add(k_norm->parameters());
    }
    if (W_gate) {
      add(W_gate->parameters());
    }
    if (indexer) {
      add(indexer->parameters());
    }
  }

  /**
   * Set (or, with null pointers, remove) the query and key norms
   */
  void set_qk_norm(RMSNormPtr q, RMSNormPtr k) {
    if (!q != !k) {
      throw std::invalid_argument(
          "MultiHeadAttention needs both query and key norms, or neither!");
    }
    q_norm = q;
    k_norm = k;
    _set_type();
    _register_params();
  }

  /**
   * Set (or, with a null pointer, remove) the output gate, from d_model to
   * num_heads * head_dim features
   */
  void set_output_gate(LinearPtr g) {
    W_gate = g;
    _set_type();
    _register_params();
  }

  /**
   * Set (or, with a null pointer, remove) the token indexer, which also needs
   * the output gate and rotary embeddings
   */
  void set_indexer(TokenIndexerPtr i) {
    if (i && (!W_gate || !rope)) {
      throw std::invalid_argument("MultiHeadAttention only supports a token "
                                  "indexer with an output gate and RoPE!");
    }
    indexer = i;
    _set_type();
    _register_params();
  }

  /**
   * Choose the oldest file format that can hold all optional parts.
   */
  void _set_type() {
    mtype = indexer  ? MULTIHEAD_ATTENTION_INDEXED_T
            : W_gate ? MULTIHEAD_ATTENTION_GATED_T
            : q_norm ? MULTIHEAD_ATTENTION_QK_NORM_T
                     : MULTIHEAD_ATTENTION_T;
  }

  std::vector<ParameterPtr> parameters() override { return param_vector; }

  void train() override {
    W_q->train();
    if (W_gate) {
      W_gate->train();
    }
    if (indexer) {
      for (const ParameterPtr &p : indexer->parameters()) {
        p->train();
      }
    }
    W_k->train();
    W_v->train();
    W_o->train();
    if (q_norm) {
      q_norm->train();
      k_norm->train();
    }
    if (rope) {
      rope->train();
    }
  }
  void eval() override {
    W_q->eval();
    if (W_gate) {
      W_gate->eval();
    }
    if (indexer) {
      for (const ParameterPtr &p : indexer->parameters()) {
        p->eval();
      }
    }
    W_k->eval();
    W_v->eval();
    W_o->eval();
    if (q_norm) {
      q_norm->eval();
      k_norm->eval();
    }
    if (rope) {
      rope->eval();
    }
  }

  /**
   * Is the KV cache in use? (It is bypassed in training mode: autograd needs
   * the whole sequence, and the cached keys and values carry no gradient.)
   */
  bool is_caching() const {
    return use_kv_cache && !(W_q && W_q->weight && W_q->weight->requires_grad);
  }

  bool is_cache_allocated() const { return k_cache || k_qcache.d; }

  void set_max_kv_seq_len(tcapint m) override {
    if (is_cache_allocated()) {
      // The cache capacity is fixed until reset_cache().
      return;
    }
    max_seq_len = m;
  }

  void set_kv_rotation(RotationType t, uint64_t seed) override {
    kv_rotation_type = t;
    kv_rotation_seed = seed;
  }

  void convert_weights(WeightFormat &f) override {
    convert_linear(W_q, f);
    convert_linear(W_k, f);
    convert_linear(W_v, f);
    convert_linear(W_o, f);
    if (W_gate) {
      convert_linear(W_gate, f);
    }
    if (indexer) {
      convert_linear(indexer->W_qk, f);
    }
    _register_params();
  }

  tcapint get_kv_cache_len() const override {
    return is_caching() ? cache_len : 0U;
  }

  void reset_cache() override {
    k_cache = nullptr;
    v_cache = nullptr;
    cache_len = 0U;
    max_seq_len = 0U;
    cache_batch = 0U;
    k_rotation = SeededRotation();
    v_rotation = SeededRotation();
    k_qcache = QuantizedKVCache{};
    v_qcache = QuantizedKVCache{};
    if (indexer) {
      indexer->reset();
    }
  }

  void migrate_cpu() override {
    W_q->migrate_cpu();
    if (W_gate) {
      W_gate->migrate_cpu();
    }
    if (indexer) {
      indexer->W_qk->migrate_cpu();
    }
    W_k->migrate_cpu();
    W_v->migrate_cpu();
    W_o->migrate_cpu();
    if (q_norm) {
      q_norm->migrate_cpu();
      k_norm->migrate_cpu();
    }
    if (rope) {
      rope->migrate_cpu();
    }
  }
  void migrate_gpu() override {
    W_q->migrate_gpu();
    if (W_gate) {
      W_gate->migrate_gpu();
    }
    if (indexer) {
      indexer->W_qk->migrate_gpu();
    }
    W_k->migrate_gpu();
    W_v->migrate_gpu();
    W_o->migrate_gpu();
    if (q_norm) {
      q_norm->migrate_gpu();
      k_norm->migrate_gpu();
    }
    if (rope) {
      rope->migrate_gpu();
    }
  }

  TensorPtr forward(const TensorPtr x) override;

  void save(std::ostream &) const override;

private:
  /**
   * Allocate the KV cache, on first use, and check that T more tokens fit.
   */
  void prepare_cache(const tcapint &B, const tcapint &T);
  /**
   * Attention with the quantized KV cache. The arguments are the outputs of
   * the projections, and of TokenIndexer::select(). The result has shape
   * (B, T, num_heads * head_dim).
   */
  TensorPtr attend_quantized(const TensorPtr &Q, const TensorPtr &K,
                             const TensorPtr &V, const tcapint &B,
                             const tcapint &T,
                             const std::vector<uint8_t> &flags);
  /**
   * Attention without a KV cache, or with one that isn't quantized
   */
  TensorPtr attend(TensorPtr Q, TensorPtr K, TensorPtr V, const symint &B,
                   const symint &T, const bool &caching,
                   const std::vector<uint8_t> &flags);
};
typedef std::shared_ptr<MultiHeadAttention> MultiHeadAttentionPtr;
} // namespace Weed
