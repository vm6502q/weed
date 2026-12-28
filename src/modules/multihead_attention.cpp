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
#include "common/parallel_for.hpp"
#include "common/serializer.hpp"
#include "common/simd_clones.hpp"
#include "ops/dense.hpp"
#include "ops/in_place.hpp"
#include "ops/triu_fill.hpp"
#include "storage/all_storage.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <limits>
#if WEED_ENABLE_PTHREAD
#include <future>
#endif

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

WEED_SIMD_CLONES
static void read_bytes(const uint8_t *codes, const real1 *center,
                       const real1 low, const real1 scale, const tcapint d,
                       real1 *vals) {
  for (tcapint j = 0U; j < d; ++j) {
    vals[j] = center[j] + low + (real1)(int)codes[j] * scale;
  }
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
  static const symint one = 1;
  if ((bits == 8) && *reinterpret_cast<const uint8_t *>(&one)) {
    // (On a little-endian CPU, this is just an array of bytes.)
    read_bytes(reinterpret_cast<const uint8_t *>(words), center, low, scale, d,
               vals);
    return;
  }
  for (tcapint j = 0U; j < d; j += vpw) {
    tcapint word = (tcapint)(*(words++));
    const tcapint end = std::min(d, j + (tcapint)vpw);
    for (tcapint k = j; k < end; ++k) {
      vals[k] = center[k] + low + (real1)(int)(word & mask) * scale;
      word >>= bits;
    }
  }
}

// ---------------------------------------------------------------------------
// Forward
// ---------------------------------------------------------------------------
TensorPtr MultiHeadAttention::forward(const TensorPtr x) {
  // x: (B, T, d_model)
  const auto &sh = x->shape;
  const symint B = sh[0];
  const symint T = sh[1];

  std::vector<LinearPtr> projections{W_q, W_k, W_v};
  if (W_gate) {
    projections.push_back(W_gate);
  }
  // The choice of tokens has no gradient. So, in training, its own projection
  // must stay out of the autograd graph.
  const bool is_training =
      x->requires_grad || (indexer && indexer->q_norm->requires_grad);
  if (indexer && !is_training) {
    projections.push_back(indexer->W_qk);
  }
  std::vector<TensorPtr> h = Linear::forward_many(x, projections);
  if (indexer && is_training) {
    const LinearPtr &l = indexer->W_qk;
    const TensorPtr xd = Tensor::detach(x);
    h.push_back(l->weight ? (xd >> Tensor::detach(l->weight)) : l->forward(xd));
  }
  TensorPtr Q = h[0U];
  TensorPtr K = h[1U];
  TensorPtr V = h[2U];

  // The KV cache is only for inference: in training mode, the whole sequence
  // is passed on every call, and gradients must flow through K and V.
  const bool caching = is_caching();
  if (caching) {
    prepare_cache((tcapint)B, (tcapint)T);
  }

  std::vector<uint8_t> flags;
  if (indexer) {
    if (!caching) {
      indexer->reset();
    }
    flags = indexer->select(h.back(), *rope, (tcapint)B, (tcapint)T);
    if (!caching) {
      indexer->reset();
    }
  }

  TensorPtr out = (caching && (kv_quant_bits > 0))
                      ? attend_quantized(Q, K, V, (tcapint)B, (tcapint)T, flags)
                      : attend(Q, K, V, B, T, caching, flags);

  // (B, T, num_heads * head_dim)
  if (W_gate) {
    const real1 *o = dense_data(out);
    const real1 *g = dense_data(h[3U]);
    if (o && g) {
      std::vector<real1> v(o, o + out->get_broadcast_size());
      dense_gate(v.data(), g, v.size());
      out = std::make_shared<Tensor>(v, out->shape, false, DeviceTag::CPU);
    } else {
      out = out * Tensor::sigmoid(h[3U]);
    }
  }

  return W_o->forward(out);
}

void MultiHeadAttention::prepare_cache(const tcapint &B, const tcapint &T) {
  if (!is_cache_allocated()) {
    if (!max_seq_len) {
      // Not set by set_max_kv_seq_len()
      max_seq_len = rope ? rope->max_seq_len : 2048U;
    }
    cache_len = 0U;
    cache_batch = B;

    if (kv_quant_bits > 0) {
      // The largest power of 2 that divides head_dim
      const size_t block = (size_t)(head_dim & -head_dim);
      k_rotation = SeededRotation(kv_rotation_type, kv_rotation_seed, block);
      v_rotation =
          SeededRotation(kv_rotation_type, kv_rotation_seed + 1U, block);

      // Pre-allocate packed caches
      // (B * num_kv_heads rows of head_dim values for each position)
      const tcapint streams = B * (tcapint)num_kv_heads;
      k_qcache.allocate(max_seq_len, streams, (tcapint)head_dim, kv_quant_bits);
      v_qcache.allocate(max_seq_len, streams, (tcapint)head_dim, kv_quant_bits);
    } else {
      const std::vector<tcapint> shape{B, (tcapint)num_kv_heads, max_seq_len,
                                       (tcapint)head_dim};
      k_cache = Tensor::zeros(shape);
      v_cache = Tensor::zeros(shape);
    }
  }

  if (cache_batch != B) {
    throw std::invalid_argument(
        "MultiHeadAttention batch size changed while the KV cache is in "
        "use! (Call reset_cache() first.)");
  }
  if ((cache_len + T) > max_seq_len) {
    throw std::length_error(
        "MultiHeadAttention KV cache is full! (Call reset_cache(), or raise "
        "the limit with set_max_kv_seq_len() before the first forward().)");
  }
  if (rope && ((cache_len + T) > rope->max_seq_len)) {
    throw std::invalid_argument(
        "Input sequence length exceeds maximum RoPE sequence length!");
  }
}

TensorPtr MultiHeadAttention::attend_quantized(
    const TensorPtr &Q, const TensorPtr &K, const TensorPtr &V,
    const tcapint &B, const tcapint &T, const std::vector<uint8_t> &flags) {
  const tcapint d = (tcapint)head_dim;
  const tcapint H = (tcapint)num_heads;
  const tcapint kv_heads = (tcapint)num_kv_heads;
  const tcapint streams = B * kv_heads;
  const tcapint pos0 = cache_len;
  const tcapint total = pos0 + T;
  const std::vector<real1> qs = to_heap(Q);
  const std::vector<real1> ks = to_heap(K);
  const std::vector<real1> vs = to_heap(V);

  // Cosine and sine for the rotary embedding, for every new position
  const tcapint half = d >> 1U;
  const tcapint pairs = rope ? (rope->rotary_dim >> 1U) : 0U;
  std::vector<real1> cosines(T * pairs), sines(T * pairs);
  for (tcapint t = 0U; pairs && (t < T); ++t) {
    rope->get_angles(pos0 + t, cosines.data() + t * pairs,
                     sines.data() + t * pairs);
  }

  // Head h, of "heads", at new position t of sequence b: with its norm, and
  // its rotary embedding
  const auto get_row = [&](const std::vector<real1> &from, const tcapint &heads,
                           const tcapint &b, const tcapint &t, const tcapint &h,
                           real1 *row) {
    for (tcapint j = 0U; j < d; ++j) {
      row[j] = from[b + B * (t + T * (h + heads * j))];
    }
  };
  const auto embed = [&](const std::vector<real1> &weight, const tcapint &t,
                         real1 *row) {
    if (!weight.empty()) {
      dense_rms_norm(row, weight.data(), 1U, d, (real1_f)RMSNorm::EPS, row);
    }
    const real1 *c = cosines.data() + t * pairs;
    const real1 *s = sines.data() + t * pairs;
    for (tcapint i = 0U; i < pairs; ++i) {
      const real1 x0 = row[i], x1 = row[i + half];
      row[i] = c[i] * x0 - s[i] * x1;
      row[i + half] = c[i] * x1 + s[i] * x0;
    }
  };
  std::vector<real1> q_weight, k_weight;
  if (q_norm) {
    q_weight = q_norm->get_weight();
    k_weight = k_norm->get_weight();
  }

  // Rotate the new keys and values, and append them. This is the "random
  // rotation" step of TurboQuant. (The seed is fixed, so that generation is
  // repeatable. TurboQuant only needs the rotation to be independent of the
  // data.) Rows are in order of sequence position.
  std::vector<real1> row(d);
  for (tcapint t = 0U; t < T; ++t) {
    for (tcapint i = 0U; i < streams; ++i) {
      const tcapint r = (pos0 + t) * streams + i;
      get_row(ks, kv_heads, i % B, t, i / B, row.data());
      embed(k_weight, t, row.data());
      k_rotation.apply(row.data(), d);
      k_qcache.write_row(r, row.data());
      get_row(vs, kv_heads, i % B, t, i / B, row.data());
      v_rotation.apply(row.data(), d);
      v_qcache.write_row(r, row.data());
    }
  }
  cache_len = total;

  // Query head h attends to key/value head h % num_kv_heads. So, a pair of a
  // sequence and a key head is independent of all of the others, and it has
  // "count" queries: T for each of the query heads in its group.
  const tcapint groups = H / kv_heads;
  const tcapint count = groups * T;
  const real1 scale = (real1)(ONE_R1_F / std::sqrt((real1_f)d));
  std::vector<real1> out(B * T * H * d);
  const auto run_stream = [&](const tcapint &i) {
    const tcapint b = i % B;
    const tcapint kv = i / B;
    std::vector<real1> q(count * d), y(count * d, ZERO_R1), v(d);
    std::vector<real1> w(count * total,
                         -std::numeric_limits<real1>::infinity());
    // Does query n attend to position p?
    const uint8_t *f = flags.empty() ? nullptr : (flags.data() + b * T * total);
    const auto is_visible = [&](const tcapint &n, const tcapint &p) {
      const tcapint t = n % T;
      return (p <= (pos0 + t)) && (!f || f[p + t * total]);
    };
    for (tcapint n = 0U; n < count; ++n) {
      real1 *qn = q.data() + n * d;
      get_row(qs, H, b, n % T, kv + kv_heads * (n / T), qn);
      embed(q_weight, n % T, qn);
      // (Match the rotated basis of the keys.)
      k_rotation.apply(qn, d);
    }

    // Read every row of the cache only once, for all of the queries. A query
    // only attends to positions up to its own.
    for (tcapint p = 0U; p < total; ++p) {
      if (f && (T == 1U) && !f[p]) {
        continue;
      }
      k_qcache.read_row(p * streams + i, v.data());
      for (tcapint n = 0U; n < count; ++n) {
        if (is_visible(n, p)) {
          w[n * total + p] = scale * dense_dot(q.data() + n * d, v.data(), d);
        }
      }
    }
    for (tcapint n = 0U; n < count; ++n) {
      real1 *wn = w.data() + n * total;
      const tcapint end = pos0 + n % T + 1U;
      const real1 top = *std::max_element(wn, wn + end);
      real1_f sum = ZERO_R1_F;
      for (tcapint p = 0U; p < end; ++p) {
        wn[p] = (real1)std::exp(wn[p] - top);
        sum += (real1_f)wn[p];
      }
      for (tcapint p = 0U; p < end; ++p) {
        wn[p] = (real1)((real1_f)wn[p] / sum);
      }
    }
    for (tcapint p = 0U; p < total; ++p) {
      if (f && (T == 1U) && !f[p]) {
        continue;
      }
      v_qcache.read_row(p * streams + i, v.data());
      for (tcapint n = 0U; n < count; ++n) {
        if (is_visible(n, p)) {
          dense_axpy(w[n * total + p], v.data(), y.data() + n * d, d);
        }
      }
    }

    // Rotate the output back from the basis of the values.
    for (tcapint n = 0U; n < count; ++n) {
      real1 *yn = y.data() + n * d;
      v_rotation.apply_inverse(yn, d);
      const tcapint h = kv + kv_heads * (n / T);
      for (tcapint j = 0U; j < d; ++j) {
        out[b + B * (n % T + T * (h + H * j))] = yn[j];
      }
    }
  };

#if WEED_ENABLE_PTHREAD
  const tcapint MIN_WORK = 1U << 18U;
  const tcapint threads =
      std::min(std::min((tcapint)pfControl.GetNumCores(), streams),
               (tcapint)(streams * total * d * (2U * count + 4U)) / MIN_WORK);
  std::atomic<tcapint> next(0U);
  const auto run = [&]() {
    for (tcapint i = next++; i < streams; i = next++) {
      run_stream(i);
    }
  };
  std::vector<std::future<void>> futures;
  for (tcapint t = 1U; t < threads; ++t) {
    futures.push_back(std::async(std::launch::async, run));
  }
  run();
  for (std::future<void> &f : futures) {
    f.get();
  }
#else
  for (tcapint i = 0U; i < streams; ++i) {
    run_stream(i);
  }
#endif

  return std::make_shared<Tensor>(out, std::vector<tcapint>{B, T, H * d}, false,
                                  DeviceTag::CPU);
}

TensorPtr MultiHeadAttention::attend(TensorPtr Q, TensorPtr K, TensorPtr V,
                                     const symint &B, const symint &T,
                                     const bool &caching,
                                     const std::vector<uint8_t> &flags) {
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

  // Absolute position of the first new token
  const tcapint pos0 = caching ? cache_len : 0U;

  // optional RoPE (like for Qwen)
  if (rope) {
    Q = rope->forward_at(Q, pos0);
    K = rope->forward_at(K, pos0);
  }

  if (caching) {
    const tcapint T_new = (tcapint)T;
    TensorPtr k_slot = Tensor::slice(k_cache, 2, cache_len, T_new);
    TensorPtr v_slot = Tensor::slice(v_cache, 2, cache_len, T_new);
    // (The cache is placed on a device by its own, full size, so the new
    // keys and values might have to be moved to it.)
    const DeviceTag cache_dtag = k_cache->storage->device;
    Weed::add_in_place(*k_slot, *(K->cast(cache_dtag)));
    Weed::add_in_place(*v_slot, *(V->cast(cache_dtag)));
    cache_len += T_new;
    K = Tensor::slice(k_cache, 2, 0, cache_len);
    V = Tensor::slice(v_cache, 2, 0, cache_len);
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
  if (!flags.empty()) {
    // The same choice of tokens, for every head
    std::vector<real1> mask(B * num_heads * T * T_k, ZERO_R1);
    for (size_t i = 0U; i < mask.size(); ++i) {
      const size_t b = i % B;
      const size_t tp = i / (B * num_heads);
      const size_t t = tp % T;
      const size_t p = tp / T;
      // (Later tokens already have this from the causal mask.)
      if ((p <= (size_t)(T_k - T) + t) && !flags[p + T_k * (t + T * b)]) {
        mask[i] = (real1)mask_val;
      }
    }
    scores =
        scores + std::make_shared<Tensor>(
                     mask, std::vector<tcapint>{(tcapint)B, (tcapint)num_heads,
                                                (tcapint)T, (tcapint)T_k});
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

  // (B, T, num_heads * head_dim)
  return Tensor::reshape(out, std::vector<symint>{B, T, num_heads * head_dim});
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
  if (W_gate) {
    Serializer::write_bool(os, (bool)q_norm);
    W_gate->save(os);
  }
  if (q_norm) {
    q_norm->save(os);
    k_norm->save(os);
  }
  if (indexer) {
    indexer->save(os);
  }
}
} // namespace Weed
