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

#include "modules/module.hpp"

namespace Weed {
/**
 * Rotary Position Embedding (contributed by Anthropic Claude)
 */
struct RoPE : public Module {
  tcapint head_dim;
  tcapint max_seq_len;
  real1_f base;
  // Like for a head of this size: only the pairs (i, i + head_dim / 2) with
  // i < rotary_dim / 2 are rotated, and the rest stay as they are. (This is
  // head_dim, unless the model has "partial" rotary embeddings.)
  tcapint rotary_dim;
  // [head_dim, head_dim] matrix form of _rotate_half(), for autograd (built
  // on first use in training mode; not serialized)
  TensorPtr rot_matrix;

  RoPE() : Module(ROPE_T) {}
  RoPE(const tcapint &head_dim_, const tcapint &max_seq_len_ = 2048U,
       const real1_f &base_ = 10000.0f, const tcapint &rotary_dim_ = 0U)
      : Module(ROPE_T), head_dim(head_dim_), max_seq_len(max_seq_len_),
        base(base_), rotary_dim(rotary_dim_ ? rotary_dim_ : head_dim_) {
    if (rotary_dim > head_dim) {
      throw std::invalid_argument("RoPE rotary_dim can't exceed head_dim!");
    }
    if (rotary_dim != head_dim) {
      mtype = PARTIAL_ROPE_T;
    }
  }

  /**
   * The cosine and sine for each rotated pair, at one position
   */
  void get_angles(const tcapint &pos, real1 *c, real1 *s) const {
    for (tcapint i = 0U; i < (rotary_dim >> 1U); ++i) {
      const real1_f theta =
          (real1_f)std::pow(base, -2.0f * (real1_f)i / (real1_f)rotary_dim);
      const real1_f angle = (real1_f)pos * theta;
      c[i] = (real1)std::cos(angle);
      s[i] = (real1)std::sin(angle);
    }
  }
  TensorPtr _rotate_half(const TensorPtr x);
  TensorPtr forward(const TensorPtr x) override { return forward_at(x, 0U); }
  /**
   * Rotate x, of shape [B, H, T, head_dim], where the first of the T tokens is
   * at absolute sequence position "offset" (nonzero when continuing from a KV
   * cache)
   */
  TensorPtr forward_at(const TensorPtr x, const tcapint &offset);
  void save(std::ostream &os) const override;
};
typedef std::shared_ptr<RoPE> RoPEPtr;
} // namespace Weed
