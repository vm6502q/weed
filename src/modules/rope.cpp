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

#include "modules/rope.hpp"
#include "common/serializer.hpp"
#include "ops/in_place.hpp"

// Rotary Position Embedding (contributed by Anthropic Claude)

namespace Weed {
TensorPtr RoPE::_rotate_half(const TensorPtr x) {
  // x shape: [B, H, T, head_dim]
  const symint B = (symint)x->shape[0U];
  const symint H = (symint)x->shape[1U];
  const symint T = (symint)x->shape[2U];
  const symint D = (symint)head_dim;
  const symint half = (symint)(head_dim >> 1U);

  if (x->requires_grad) {
    // The in-place fill below is invisible to autograd, so, in training mode,
    // apply the same map, [x0, x1] -> [-x1, x0], as a (constant) matrix
    // product: (x R)[j] = sum_i x[i] R[i, j]
    if (!rot_matrix) {
      std::vector<real1> r((size_t)(D * D), ZERO_R1);
      for (symint j = 0; j < half; ++j) {
        // col-major: R[i, j] is at index i + j * D
        r[(size_t)((j + half) + j * D)] = -ONE_R1; // out[j] = -x[j + half]
        r[(size_t)(j + (j + half) * D)] = ONE_R1;  // out[j + half] = x[j]
      }
      rot_matrix = std::make_shared<Tensor>(
          r, std::vector<tcapint>{(tcapint)D, (tcapint)D}, false);
    }

    return x >> rot_matrix;
  }

  // Allocate output container — same shape as x
  TensorPtr out = Tensor::zeros(
      {(tcapint)B, (tcapint)H, (tcapint)T, (tcapint)D}, x->requires_grad, false,
      x->storage->dtype, x->storage->device, x->storage->get_device_id());

  // Slice x into first and second halves along last dim
  TensorPtr x0 = Tensor::slice(x, 3, 0U, (tcapint)half);   // [..., :half]
  TensorPtr x1 = Tensor::slice(x, 3, half, (tcapint)half); // [..., half:]

  // Slice output container into two windows
  TensorPtr out0 = Tensor::slice(out, 3, 0U, (tcapint)half);   // [..., :half]
  TensorPtr out1 = Tensor::slice(out, 3, half, (tcapint)half); // [..., half:]

  // Fill: out = [-x1, x0]
  Weed::add_in_place(*out0, *(x1 * real1(-1.0f)));
  Weed::add_in_place(*out1, *x0);

  return out;
}

TensorPtr RoPE::forward_at(const TensorPtr x, const tcapint &offset) {
  const symint T = (symint)x->shape[2U];

  if ((offset + (tcapint)T) > max_seq_len) {
    throw std::invalid_argument(
        "Input sequence length exceeds maximum RoPE sequence length!");
  }

  // The rotated pairs are (i, i + head_dim / 2), to match _rotate_half(), which
  // maps [x0, x1] -> [-x1, x0] on the two halves of the last dimension. (This
  // is also the convention of the reference Qwen and Llama implementations.)
  //
  // These are computed when needed: a table for every position would be large,
  // for a long context, and all but a few of its rows would be idle.
  const tcapint half = head_dim >> 1U;
  const tcapint rows = (tcapint)T;
  std::vector<real1> cos_data(rows * head_dim, ONE_R1);
  std::vector<real1> sin_data(rows * head_dim, ZERO_R1);
  for (tcapint i = 0U; i < (rotary_dim >> 1U); ++i) {
    const real1_f theta =
        (real1_f)std::pow(base, -2.0f * (real1_f)i / (real1_f)rotary_dim);
    for (tcapint t = 0U; t < rows; ++t) {
      const real1_f angle = (real1_f)(offset + t) * theta;
      cos_data[t + i * rows] = (real1)std::cos(angle);
      sin_data[t + i * rows] = (real1)std::sin(angle);
      cos_data[t + (i + half) * rows] = cos_data[t + i * rows];
      sin_data[t + (i + half) * rows] = sin_data[t + i * rows];
    }
  }
  const std::vector<tcapint> table_shape{rows, head_dim};
  TensorPtr c = std::make_shared<Tensor>(cos_data, table_shape);
  TensorPtr s = std::make_shared<Tensor>(sin_data, table_shape);

  // Broadcast cos/sin to [1, 1, T, head_dim]
  TensorPtr cos_b = Tensor::reshape(c, {1, 1, T, (symint)head_dim});
  TensorPtr sin_b = Tensor::reshape(s, {1, 1, T, (symint)head_dim});

  TensorPtr toRet = x * cos_b + _rotate_half(x) * sin_b;

  sin_b = nullptr;
  cos_b = nullptr;
  s = nullptr;
  c = nullptr;

  return toRet;
}

void RoPE::save(std::ostream &os) const {
  Module::save(os);
  Serializer::write_tcapint(os, head_dim);
  Serializer::write_tcapint(os, max_seq_len);
  Serializer::write_real1_f(os, base);
  if (mtype == PARTIAL_ROPE_T) {
    Serializer::write_tcapint(os, rotary_dim);
  }
}
} // namespace Weed
