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
#include "modules/rope.hpp"

namespace Weed {
/**
 * Chooses which earlier tokens an attention layer looks at (like for Qwen4),
 * for inference
 *
 * Consecutive tokens form groups of "group_size", and each complete group has
 * one key: the average over its tokens. A token only attends to the (budget /
 * group_size) groups that match its queries best, and to the tokens after the
 * last complete group. So, up to "budget" tokens, this changes nothing.
 */
struct TokenIndexer {
  tcapint num_heads; // of the queries. (There is one head of keys.)
  tcapint head_dim;
  tcapint budget; // in tokens
  tcapint group_size;
  real1_f eps;
  LinearPtr W_qk; // queries, one head at a time, and then keys
  ParameterPtr q_norm;
  ParameterPtr k_norm;

  // State after "len" tokens
  tcapint len = 0U;
  // For each sequence, the sum over the last, incomplete group
  std::vector<std::vector<real1>> partial;
  // For each sequence, one row for each complete group
  std::vector<std::vector<real1>> keys;

  TokenIndexer() {}
  TokenIndexer(const tcapint &d_model, const tcapint &num_heads_,
               const tcapint &head_dim_, const tcapint &budget_,
               const tcapint &group_size_, const real1_f &eps_ = 1e-6f);

  void reset() {
    len = 0U;
    partial.clear();
    keys.clear();
  }

  /**
   * Add T tokens for each of B sequences, given the output of W_qk
   *
   * Returns flags, [tokens so far, T, B] in column-major order, for whether
   * each new token attends to each token so far, or an empty vector if every
   * token attends to all tokens up to itself.
   */
  std::vector<uint8_t> select(const TensorPtr &qk, const RoPE &rope,
                              const tcapint &B, const tcapint &T);

  std::vector<ParameterPtr> parameters() const {
    std::vector<ParameterPtr> p = W_qk->parameters();
    p.push_back(q_norm);
    p.push_back(k_norm);

    return p;
  }

  void save(std::ostream &os) const;
  static std::shared_ptr<TokenIndexer> load(std::istream &is);

private:
  void check() const;
};
typedef std::shared_ptr<TokenIndexer> TokenIndexerPtr;
} // namespace Weed
