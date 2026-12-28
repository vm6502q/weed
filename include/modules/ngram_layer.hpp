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

#include <fstream>

namespace Weed {
/**
 * A lookup table that can be larger than memory
 *
 * A model file keeps its table: only the rows that are used are read from
 * there. (The operating system then keeps them in otherwise unused memory.)
 */
struct RowTable {
  tcapint rows = 0U;
  tcapint dim = 0U;
  /**
   * 32 for float, 16 for bfloat16, or 8 for a (float) scale for each row, and
   * then integers
   */
  symint bits = 32;

  RowTable() {}
  RowTable(const tcapint &dim_, const std::vector<real1> &values);

  size_t row_bytes() const {
    return (bits == 8) ? (sizeof(float) + dim) : ((size_t)(bits >> 3) * dim);
  }
  /**
   * Read rows, in any order, to [dim, ids.size()], in column-major order.
   */
  std::vector<real1> read(const std::vector<tcapint> &ids);

  void save(std::ostream &os) const;
  static std::shared_ptr<RowTable> load(std::istream &is);

  /**
   * While this exists, tables that are loaded in this thread stay in the file
   * at "path", which the istream must be reading from its start.
   */
  struct FileScope {
    std::string previous;
    FileScope(const std::string &path);
    ~FileScope();
  };

private:
  // Either in memory, or at an offset in a file
  std::vector<char> data;
  std::string path;
  mutable std::ifstream file;
  uint64_t offset = 0U;
};
typedef std::shared_ptr<RowTable> RowTablePtr;

/**
 * Features for each token and the few before it, from a table (like for Qwen4)
 *
 * Each sequence of 2, 3, ..., ngram_size tokens is hashed to several rows of
 * the table. Projections of these are a value, which is added to every residual
 * stream, and keys, which decide by how much for each.
 *
 * In training mode, every call starts new sequences, and the table stays as it
 * is. (It is most of the parameters of a model, and few of its rows would
 * change.)
 */
struct NgramLayer : public Module {
  tcapint d_model;
  tcapint streams;
  tcapint ngram_size;
  tcapint heads_per_ngram;
  symint
      separator; // The token that ends a text. (None are combined across it.)
  tcapint conv_size;
  real1_f eps;
  std::vector<symint> multipliers; // for each position in the sequence
  std::vector<symint> sizes;       // for each head, its part of the table
  std::vector<symint> offsets;
  RowTablePtr table;
  LinearPtr W_key;
  LinearPtr W_value;
  ParameterPtr norm_key; // [streams * d_model], and so are the next two
  ParameterPtr norm_query;
  ParameterPtr norm_conv;
  ParameterPtr conv; // [conv_size, streams * d_model]

  // State
  SymbolTensorPtr token_ids;
  tcapint cache_batch = 0U;
  // The last (ngram_size - 1) tokens, for each sequence
  std::vector<symint> last_ids;
  // The last inputs of the convolution, for each sequence: [streams * d_model,
  // history()]
  std::vector<real1> conv_state;

  NgramLayer() : Module(NGRAM_LAYER_T) {}

  // The convolution skips over the tokens that share an n-gram.
  tcapint history() const { return (conv_size - 1U) * ngram_size; }
  tcapint heads() const { return (ngram_size - 1U) * heads_per_ngram; }
  void check() const;

  std::vector<ParameterPtr> parameters() override;
  void migrate_cpu() override {
    W_key->migrate_cpu();
    W_value->migrate_cpu();
  }
  void migrate_gpu() override {
    W_key->migrate_gpu();
    W_value->migrate_gpu();
  }
  void convert_weights(WeightFormat &f) override {
    convert_linear(W_key, f);
    convert_linear(W_value, f);
  }
  void reset_cache() override {
    cache_batch = 0U;
    last_ids.clear();
    conv_state.clear();
  }
  void set_token_ids(const SymbolTensorPtr &ids) override { token_ids = ids; }

  /**
   * The rows of the table for T new tokens in each of B sequences: heads() for
   * each token, then tokens, then sequences
   */
  std::vector<tcapint> hash(const std::vector<symint> &ids, const tcapint &B,
                            const tcapint &T);
  /**
   * Add the features to x, [B, T, streams * d_model] in column-major order.
   * (Call set_token_ids() first.)
   */
  void add_to(std::vector<real1> &x, const tcapint &B, const tcapint &T);
  TensorPtr forward(const TensorPtr x) override;

  void save(std::ostream &os) const override;
  /**
   * Load all that follows the module type
   */
  static ModulePtr load_ngram(std::istream &is);

private:
  /**
   * The rows of the table for each of the token ids: [B, T, heads() *
   * table->dim], in column-major order
   */
  std::vector<real1> look_up(const tcapint &B, const tcapint &T);
  TensorPtr forward_train(const TensorPtr &x);
};
typedef std::shared_ptr<NgramLayer> NgramLayerPtr;
} // namespace Weed
