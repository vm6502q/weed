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

#include "modules/multihead_attention.hpp"
#include "common/serializer.hpp"
#include "ops/in_place.hpp"
#include "ops/triu_fill.hpp"
#include "tensors/real_tensor.hpp"

#include <cmath>
#include <random>

namespace Weed {

// ---------------------------------------------------------------------------
// TurboQuant helpers
// ---------------------------------------------------------------------------

// Step size of the b-bit uniform quantizer with the least mean squared error,
// for a standard normal distribution
static real1 normal_quantizer_step(const int bits) {
  static const real1_f steps[8U] = {1.596f,  0.9957f, 0.5860f, 0.3352f,
                                    0.1881f, 0.1041f, 0.0569f, 0.0308f};
  if (bits <= 8) {
    return (real1)steps[bits - 1];
  }

  // Past the table, widen the range slightly with every bit.
  return (real1)((2.0f * (3.94f + 0.35f * (bits - 8))) / (1 << bits));
}

void QuantizedKVCache::allocate(const tcapint max_positions,
                                const tcapint streams_, const tcapint d_,
                                const int bits_) {
  if ((bits_ < 1) || (bits_ > 16)) {
    throw std::invalid_argument(
        "KV cache quantization must use between 1 and 16 bits!");
  }
  streams = streams_;
  d = d_;
  bits = bits_;
  const tcapint exact_positions =
      std::min((tcapint)EXACT_POSITIONS, max_positions);
  exact_rows = exact_positions * streams;
  const tcapint quant_rows = (max_positions - exact_positions) * streams;
  const int vpw = values_per_word();
  const tcapint words_per_row = (d + vpw - 1) / vpw;
  packed.assign(quant_rows * words_per_row, 0);
  scales.assign(quant_rows, ZERO_R1);
  exact.assign(exact_rows * d, ZERO_R1);
  centers.clear();
}

void QuantizedKVCache::set_centers() {
  centers.assign(streams * d, ZERO_R1);
  // Skip the first position, which is typically an outlier.
  const real1 weight = ONE_R1 / (real1)(EXACT_POSITIONS - 1U);
  for (tcapint r = streams; r < exact_rows; ++r) {
    const real1 *vals = exact.data() + r * d;
    real1 *center = centers.data() + (r % streams) * d;
    for (tcapint j = 0U; j < d; ++j) {
      center[j] += weight * vals[j];
    }
  }
}

void QuantizedKVCache::write_row(const tcapint row_, const real1 *vals) {
  if (row_ < exact_rows) {
    std::copy(vals, vals + d, exact.data() + row_ * d);
    return;
  }
  if (centers.empty()) {
    set_centers();
  }
  const tcapint row = row_ - exact_rows;
  const real1 *center = centers.data() + (row_ % streams) * d;
  const int vpw = values_per_word();
  const real1 half_levels = (real1)(1 << (bits - 1));
  const int max_bucket = (1 << bits) - 1;
  const tcapint words_per_row = (d + vpw - 1) / vpw;
  symint *words = packed.data() + row * words_per_row;
  std::fill(words, words + words_per_row, 0);
  scales[row] = ZERO_R1;

  real1_f sqr_norm = ZERO_R1_F;
  for (tcapint j = 0U; j < d; ++j) {
    const real1_f v = (real1_f)(vals[j] - center[j]);
    sqr_norm += v * v;
  }
  const real1 rms = (real1)std::sqrt(sqr_norm / (real1_f)d);
  const real1 step = rms * normal_quantizer_step(bits);
  if (!(step > ZERO_R1)) {
    // All zeros
    return;
  }

  // Bucket b stands for the value (b - half_levels + 1/2) * scale.
  real1_f dot = ZERO_R1_F;
  real1_f sqr_code = ZERO_R1_F;
  for (tcapint j = 0U; j < d; ++j) {
    const real1 v = vals[j] - center[j];
    const int bucket = std::max(
        0, std::min(max_bucket, (int)std::floor(v / step + half_levels)));
    const real1_f code = (real1_f)bucket - (real1_f)half_levels + 0.5f;
    dot += code * (real1_f)v;
    sqr_code += code * code;
    words[j / vpw] |= (symint)((tcapint)bucket << ((j % vpw) * bits));
  }

  // The least-squares scale, given the buckets
  scales[row] = (real1)(dot / sqr_code);
}

void QuantizedKVCache::read_row(const tcapint row_, real1 *vals) const {
  if (row_ < exact_rows) {
    const real1 *src = exact.data() + row_ * d;
    std::copy(src, src + d, vals);
    return;
  }
  const tcapint row = row_ - exact_rows;
  const real1 *center = centers.data() + (row_ % streams) * d;
  const int vpw = values_per_word();
  const real1 half_levels = (real1)(1 << (bits - 1));
  const tcapint mask = ((tcapint)1U << bits) - 1U;
  const tcapint words_per_row = (d + vpw - 1) / vpw;
  const symint *words = packed.data() + row * words_per_row;
  const real1 scale = scales[row];
  const real1 low = (real1)(0.5f - half_levels) * scale;
  for (tcapint j = 0U; j < d; j += vpw) {
    tcapint word = (tcapint)(*(words++));
    const tcapint end = std::min(d, j + (tcapint)vpw);
    for (tcapint k = j; k < end; ++k) {
      vals[k] = center[k] + low + (real1)(int)(word & mask) * scale;
      word >>= bits;
    }
  }
}

void QuantizedKVCache::read_columns(const tcapint rows, real1 *vals) const {
  // Go by blocks of rows, for the sake of the CPU cache.
  constexpr tcapint BLOCK = 64U;
  std::vector<real1> buf(BLOCK * d);
  for (tcapint r = 0U; r < rows; r += BLOCK) {
    const tcapint n = std::min((tcapint)BLOCK, rows - r);
    for (tcapint i = 0U; i < n; ++i) {
      read_row(r + i, buf.data() + i * d);
    }
    for (tcapint j = 0U; j < d; ++j) {
      real1 *out = vals + r + rows * j;
      for (tcapint i = 0U; i < n; ++i) {
        out[i] = buf[i * d + j];
      }
    }
  }
}

// Build a random orthogonal rotation matrix of size d×d using
// Householder reflections (a simple QR via random Gaussian matrix).
// This is the "random rotation" step of TurboQuant.
// (The seed is fixed, so that generation is repeatable. TurboQuant only needs
// the rotation to be independent of the data.)
static std::vector<real1> make_random_rotation(const tcapint d,
                                               const unsigned seed) {
  std::mt19937 rng(seed);
  std::normal_distribution<real1> normal(0.0f, 1.0f);

  // Fill d×d matrix with iid Gaussians (column-major)
  std::vector<real1> R(d * d);
  for (auto &v : R) {
    v = normal(rng);
  }

  // Gram-Schmidt orthogonalization (column-major: column j starts at R[j*d])
  for (tcapint j = 0U; j < d; ++j) {
    // Normalize column j
    real1 norm = ZERO_R1;
    for (tcapint i = 0U; i < d; ++i) {
      norm += R[j * d + i] * R[j * d + i];
    }
    norm = std::sqrt(norm);
    if (norm < 1e-8f) {
      norm = 1e-8f;
    }
    for (tcapint i = 0U; i < d; ++i) {
      R[j * d + i] /= norm;
    }
    // Subtract projection onto column j from all subsequent columns
    for (tcapint k = j + 1U; k < d; ++k) {
      real1 dot = ZERO_R1;
      for (tcapint i = 0U; i < d; ++i) {
        dot += R[j * d + i] * R[k * d + i];
      }
      for (tcapint i = 0U; i < d; ++i) {
        R[k * d + i] -= dot * R[j * d + i];
      }
    }
  }

  return R;
}

// Apply rotation R (d×d, column-major) to the last dimension of x.
// x has shape [..., d]; result has same shape.
static TensorPtr apply_rotation(const TensorPtr &x, const std::vector<real1> &R,
                                const tcapint d) {
  // Flatten x to [..., d], matmul with R, reshape back.
  // R as a Tensor: shape [d, d], column-major (already in our format).
  const std::vector<tcapint> x_shape = x->shape;
  const tcapint outer = x->get_broadcast_size() / d;

  TensorPtr x_flat =
      Tensor::reshape(x, std::vector<symint>{(symint)outer, (symint)d});
  TensorPtr R_tensor = std::make_shared<Tensor>(R, std::vector<tcapint>{d, d});
  TensorPtr y_flat = x_flat >> R_tensor;

  // Reshape back to original shape
  std::vector<symint> out_shape(x_shape.begin(), x_shape.end());
  return Tensor::reshape(y_flat, out_shape);
}

// ---------------------------------------------------------------------------
// Forward
// ---------------------------------------------------------------------------
TensorPtr MultiHeadAttention::forward(const TensorPtr x) {
  // x: (B, T, d_model)
  const auto &sh = x->shape;
  const symint B = sh[0];
  const symint T = sh[1];

  TensorPtr Q = W_q->forward(x);
  TensorPtr K = W_k->forward(x);
  TensorPtr V = W_v->forward(x);

  Q = Tensor::reshape(Q, std::vector<symint>{B, T, num_heads, head_dim});
  K = Tensor::reshape(K, std::vector<symint>{B, T, num_kv_heads, head_dim});
  V = Tensor::reshape(V, std::vector<symint>{B, T, num_kv_heads, head_dim});

  // optional query and key norms (like for Qwen3)
  if (q_norm) {
    Q = q_norm->forward(Q);
    K = k_norm->forward(K);
  }

  Q = Tensor::transpose(Q, 1, 2); // [B, num_heads,  T, head_dim]
  K = Tensor::transpose(K, 1, 2); // [B, kv_heads,   T, head_dim]
  V = Tensor::transpose(V, 1, 2); // [B, kv_heads,   T, head_dim]

  // The KV cache is only for inference: in training mode, the whole sequence
  // is passed on every call, and gradients must flow through K and V.
  const bool caching = is_caching();

  // Absolute position of the first new token
  const tcapint pos0 = caching ? cache_len : 0U;

  // optional RoPE (like for Qwen)
  if (rope) {
    Q = rope->forward_at(Q, pos0);
    K = rope->forward_at(K, pos0);
  }

  if (caching) {
    const tcapint T_new = (tcapint)T;

    if (!is_cache_allocated()) {
      if (!max_seq_len) {
        // Not set by set_max_kv_seq_len()
        max_seq_len = rope ? rope->max_seq_len : 2048U;
      }
      cache_len = 0U;
      cache_batch = (tcapint)B;

      if (kv_quant_bits > 0) {
        k_rotation = make_random_rotation((tcapint)head_dim, 1U);
        v_rotation = make_random_rotation((tcapint)head_dim, 2U);

        // Precompute transpose (column-major transpose: swap i,j indices)
        v_rotation_trans.resize(head_dim * head_dim);
        for (tcapint i = 0U; i < (tcapint)head_dim; ++i) {
          for (tcapint j = 0U; j < (tcapint)head_dim; ++j) {
            v_rotation_trans[i * head_dim + j] = v_rotation[j * head_dim + i];
          }
        }

        // Pre-allocate packed caches
        // (B * num_kv_heads rows of head_dim values for each position)
        const tcapint streams = (tcapint)B * (tcapint)num_kv_heads;
        k_qcache.allocate(max_seq_len, streams, (tcapint)head_dim,
                          kv_quant_bits);
        v_qcache.allocate(max_seq_len, streams, (tcapint)head_dim,
                          kv_quant_bits);
      } else {
        k_cache = Tensor::zeros({(tcapint)B, (tcapint)num_kv_heads, max_seq_len,
                                 (tcapint)head_dim});
        v_cache = Tensor::zeros({(tcapint)B, (tcapint)num_kv_heads, max_seq_len,
                                 (tcapint)head_dim});
      }
    }

    if (cache_batch != (tcapint)B) {
      throw std::invalid_argument(
          "MultiHeadAttention batch size changed while the KV cache is in "
          "use! (Call reset_cache() first.)");
    }
    if ((cache_len + T_new) > max_seq_len) {
      throw std::length_error(
          "MultiHeadAttention KV cache is full! (Call reset_cache(), or raise "
          "the limit with set_max_kv_seq_len() before the first forward().)");
    }

    // Rotate K and V before storing
    TensorPtr K_store = K;
    TensorPtr V_store = V;
    if (kv_quant_bits > 0) {
      K_store = apply_rotation(K, k_rotation, (tcapint)head_dim);
      V_store = apply_rotation(V, v_rotation, (tcapint)head_dim);
    }

    if (kv_quant_bits > 0) {
      // Write new tokens into packed cache
      // K_store shape: [B, num_kv_heads, T_new, head_dim]
      // Tensors are column-major, so in the flattened [n_rows, head_dim] view,
      // row r = b + B * (h + num_kv_heads * t): rows are appended in order of
      // sequence position, and element (r, j) is at flat index r + n_rows * j.
      const tcapint hd = (tcapint)head_dim;
      const tcapint rows_per_pos = (tcapint)B * (tcapint)num_kv_heads;
      const tcapint n_rows = rows_per_pos * T_new;
      // (Copy to CPU in one read: indexing GPU storage directly would be a
      // separate, blocking transfer for every element.)
      TensorPtr K_flat_ptr =
          Tensor::reshape(K_store,
                          std::vector<symint>{(symint)n_rows, (symint)hd})
              ->cast(DeviceTag::CPU);
      TensorPtr V_flat_ptr =
          Tensor::reshape(V_store,
                          std::vector<symint>{(symint)n_rows, (symint)hd})
              ->cast(DeviceTag::CPU);
      RealTensor *K_flat = static_cast<RealTensor *>(K_flat_ptr.get());
      RealTensor *V_flat = static_cast<RealTensor *>(V_flat_ptr.get());

      // Write rows into packed cache
      const tcapint base_row = cache_len * rows_per_pos;
      std::vector<real1> row_buf(hd);
      for (tcapint i = 0U; i < n_rows; ++i) {
        for (tcapint j = 0U; j < hd; ++j) {
          row_buf[j] = (*K_flat)[i + n_rows * j];
        }
        k_qcache.write_row(base_row + i, row_buf.data());
        for (tcapint j = 0U; j < hd; ++j) {
          row_buf[j] = (*V_flat)[i + n_rows * j];
        }
        v_qcache.write_row(base_row + i, row_buf.data());
      }
      cache_len += T_new;

      // Reconstruct K and V tensors from packed cache for attention
      // (column-major: element (r, j) goes to flat index r + total_rows * j)
      const tcapint total_rows = cache_len * rows_per_pos;
      std::vector<real1> k_data(total_rows * hd);
      std::vector<real1> v_data(total_rows * hd);
      k_qcache.read_columns(total_rows, k_data.data());
      v_qcache.read_columns(total_rows, v_data.data());

      K = std::make_shared<Tensor>(
          k_data, std::vector<tcapint>{(tcapint)B, (tcapint)num_kv_heads,
                                       cache_len, hd});
      V = std::make_shared<Tensor>(
          v_data, std::vector<tcapint>{(tcapint)B, (tcapint)num_kv_heads,
                                       cache_len, hd});

      // Rotate Q to match rotated K basis
      Q = apply_rotation(Q, k_rotation, (tcapint)head_dim);

    } else {
      // Unquantized path — unchanged
      TensorPtr k_slot = Tensor::slice(k_cache, 2, cache_len, T_new);
      TensorPtr v_slot = Tensor::slice(v_cache, 2, cache_len, T_new);
      // (The cache is placed on a device by its own, full size, so the new
      // keys and values might have to be moved to it.)
      const DeviceTag cache_dtag = k_cache->storage->device;
      Weed::add_in_place(*k_slot, *(K_store->cast(cache_dtag)));
      Weed::add_in_place(*v_slot, *(V_store->cast(cache_dtag)));
      cache_len += T_new;
      K = Tensor::slice(k_cache, 2, 0, cache_len);
      V = Tensor::slice(v_cache, 2, 0, cache_len);
    }
  }

  // GQA: query head h attends to key/value head h % num_kv_heads. (Tensors are
  // column-major, so h is kv_head + num_kv_heads * g, for g in the group.)
  // Instead of copying K and V for every query head in the group, let the group
  // share them, by treating it as part of the query sequence index: that takes
  // no more than a change of shape.
  const symint groups = num_heads / num_kv_heads;
  const symint T_k = (symint)K->shape[2];
  if (groups > 1) {
    Q = Tensor::reshape(
        Q, std::vector<symint>{B, num_kv_heads, groups * T, head_dim});
  }

  // scores = Q K^T
  TensorPtr Kt = Tensor::transpose(K, -2, -1);
  TensorPtr scores = Q >> Kt;
  Q = nullptr;

  // scale
  scores = scores / real1(std::sqrt((real1)head_dim));

  if (groups > 1) {
    scores = Tensor::reshape(scores, std::vector<symint>{B, num_heads, T, T_k});
  }

  // Causal mask — only when seq_len > 1
  if (T > 1) {
    const tcapint T_q = (tcapint)T;
    TensorPtr mask = Tensor::zeros({T_q, (tcapint)T_k});
    // Query i is at absolute position (T_k - T_q) + i, when keys from earlier
    // calls are in the KV cache, and it may attend to every key up to itself.
    Weed::triu_fill(*mask, mask_val, ((tcapint)T_k - T_q) + 1U);
    scores = scores + mask;
  }

  K = nullptr;
  Kt = nullptr;

  // softmax over last axis
  TensorPtr weights = Tensor::softmax(scores, -1);

  // out = weights V
  if (groups > 1) {
    weights = Tensor::reshape(
        weights, std::vector<symint>{B, num_kv_heads, groups * T, T_k});
  }
  TensorPtr out = weights >> V;
  if (groups > 1) {
    out = Tensor::reshape(out, std::vector<symint>{B, num_heads, T, head_dim});
  }

  V = nullptr;
  weights = nullptr;

  // (B, T, H, head_dim)
  out = Tensor::transpose(out, 1, 2);

  // TurboQuant: rotate output back from V's rotated basis
  if (caching && kv_quant_bits > 0) {
    out = apply_rotation(out, v_rotation_trans, (tcapint)head_dim);
  }

  // (B, T, num_heads * head_dim)
  const symint attn_dim = (symint)num_heads * (symint)head_dim;
  out = Tensor::reshape(out, {B, T, attn_dim});
  out = W_o->forward(out);

  return out;
}

void MultiHeadAttention::save(std::ostream &os) const {
  Module::save(os);
  Serializer::write_real1_f(os, mask_val);
  Serializer::write_symint(os, d_model);
  Serializer::write_symint(os, num_heads);
  Serializer::write_symint(os, num_kv_heads);
  Serializer::write_symint(os, head_dim);
  Serializer::write_bool(os, use_kv_cache);
  Serializer::write_symint(os, (symint)kv_quant_bits);
  W_q->save(os);
  W_k->save(os);
  W_v->save(os);
  W_o->save(os);
  Serializer::write_bool(os, (bool)rope);
  if (rope) {
    rope->save(os);
  }
  if (q_norm) {
    q_norm->save(os);
    k_norm->save(os);
  }
}
} // namespace Weed
