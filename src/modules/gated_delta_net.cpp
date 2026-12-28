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

#include "modules/gated_delta_net.hpp"
#include "common/serializer.hpp"
#include "common/simd_clones.hpp"
#include "ops/dense.hpp"
#include "ops/dense_grad.hpp"
#include "storage/all_storage.hpp"

#include <algorithm>
#include <cmath>
#include <mutex>

namespace Weed {
static real1 silu(const real1 &x) { return x / (ONE_R1 + (real1)std::exp(-x)); }

// Divide by the length of a vector (like the reference implementation)
static void normalize(real1 *v, const tcapint &n) {
  real1_f sqr = ZERO_R1_F;
  for (tcapint i = 0U; i < n; ++i) {
    sqr += (real1_f)v[i] * (real1_f)v[i];
  }
  const real1 s = (real1)(ONE_R1_F / std::sqrt(sqr + 1e-6f));
  for (tcapint i = 0U; i < n; ++i) {
    v[i] *= s;
  }
}

// Let the memory S, [key_dim, value_dim], fade, and read what it has for a key.
WEED_SIMD_CLONES
static void recall(real1 *S, const real1 *k, const real1 decay,
                   const tcapint key_dim, const tcapint value_dim, real1 *y) {
  for (tcapint i = 0U; i < key_dim; ++i) {
    real1 *row = S + i * value_dim;
    const real1 ki = k[i];
    for (tcapint j = 0U; j < value_dim; ++j) {
      row[j] *= decay;
      y[j] += ki * row[j];
    }
  }
}

// Add a value for a key to the memory, and then read what it has for a query.
WEED_SIMD_CLONES
static void store(real1 *S, const real1 *k, const real1 *v, const real1 *q,
                  const real1 q_scale, const tcapint key_dim,
                  const tcapint value_dim, real1 *y) {
  for (tcapint i = 0U; i < key_dim; ++i) {
    real1 *row = S + i * value_dim;
    const real1 ki = k[i];
    const real1 qi = q_scale * q[i];
    for (tcapint j = 0U; j < value_dim; ++j) {
      row[j] += ki * v[j];
      y[j] += qi * row[j];
    }
  }
}

GatedDeltaNet::GatedDeltaNet(const tcapint &d_model_,
                             const tcapint &num_key_heads_,
                             const tcapint &num_value_heads_,
                             const tcapint &key_dim_, const tcapint &value_dim_,
                             const tcapint &conv_size_, const real1_f &eps_)
    : Module(GATED_DELTA_NET_T), d_model(d_model_),
      num_key_heads(num_key_heads_), num_value_heads(num_value_heads_),
      key_dim(key_dim_), value_dim(value_dim_), conv_size(conv_size_),
      eps(eps_) {
  check();
  const tcapint features = num_value_heads * value_dim;
  W_qkv = std::make_shared<Linear>(d_model, qkv_features(), false);
  W_gate = std::make_shared<Linear>(d_model, features, false);
  W_beta = std::make_shared<Linear>(d_model, num_value_heads, false);
  W_alpha = std::make_shared<Linear>(d_model, num_value_heads, false);
  W_o = std::make_shared<Linear>(features, d_model, false);
  // Start with a convolution that does nothing
  std::vector<real1> c(conv_size * qkv_features(), ZERO_R1);
  for (tcapint i = conv_size - 1U; i < c.size(); i += conv_size) {
    c[i] = ONE_R1;
  }
  conv = std::make_shared<Parameter>(
      c, std::vector<tcapint>{conv_size, qkv_features()});
  const std::vector<tcapint> heads{num_value_heads};
  alpha_bias = std::make_shared<Parameter>(
      std::vector<real1>(num_value_heads, ONE_R1), heads);
  alpha_log = std::make_shared<Parameter>(
      std::vector<real1>(num_value_heads, ZERO_R1), heads);
  norm = std::make_shared<Parameter>(std::vector<real1>(value_dim, ONE_R1),
                                     std::vector<tcapint>{value_dim});
}

void GatedDeltaNet::check() const {
  if (!num_key_heads || !key_dim || !value_dim || !conv_size ||
      !num_value_heads || (num_value_heads % num_key_heads)) {
    throw std::invalid_argument("GatedDeltaNet needs nonzero sizes, and a "
                                "multiple of num_key_heads for "
                                "num_value_heads!");
  }
}

std::vector<ParameterPtr> GatedDeltaNet::parameters() {
  std::vector<ParameterPtr> out{conv, alpha_bias, alpha_log, norm};
  for (const LinearPtr &l : {W_qkv, W_gate, W_beta, W_alpha, W_o}) {
    const std::vector<ParameterPtr> p = l->parameters();
    out.insert(out.end(), p.begin(), p.end());
  }

  return out;
}

void GatedDeltaNet::train() {
  for (const ParameterPtr &p : parameters()) {
    p->train();
  }
}
void GatedDeltaNet::eval() {
  for (const ParameterPtr &p : parameters()) {
    p->eval();
  }
}
// (The other parameters are tiny, and only used on the CPU.)
void GatedDeltaNet::migrate_cpu() {
  for (const LinearPtr &l : {W_qkv, W_gate, W_beta, W_alpha, W_o}) {
    l->migrate_cpu();
  }
}
void GatedDeltaNet::migrate_gpu() {
  for (const LinearPtr &l : {W_qkv, W_gate, W_o}) {
    l->migrate_gpu();
  }
}

void GatedDeltaNet::convert_weights(WeightFormat &f) {
  // (W_beta and W_alpha are tiny, and errors in them would add up over many
  // tokens, so they keep full precision.)
  convert_linear(W_qkv, f);
  convert_linear(W_gate, f);
  convert_linear(W_o, f);
}

TensorPtr GatedDeltaNet::forward(const TensorPtr x) {
  if ((x->shape.size() != 3U) || (x->shape[2U] != d_model)) {
    throw std::invalid_argument(
        "GatedDeltaNet input must have shape [batch, tokens, d_model]!");
  }
  if (x->requires_grad || conv->requires_grad) {
    return forward_train(x);
  }

  const tcapint B = x->shape[0U];
  const tcapint T = x->shape[1U];
  const tcapint rows = B * T;
  const tcapint features = qkv_features();
  const tcapint out_features = num_value_heads * value_dim;
  const tcapint memory_size = key_dim * value_dim;
  const tcapint history = conv_size - 1U;

  if (!cache_batch) {
    cache_batch = B;
    conv_state.assign(B * history * features, ZERO_R1);
    memory.assign(B * num_value_heads * memory_size, ZERO_R1);
  } else if (cache_batch != B) {
    throw std::invalid_argument("GatedDeltaNet batch size changed while its "
                                "state is in use! (Call reset_cache() first.)");
  }

  // Element (b, t, j) of these is at b + B * (t + T * j).
  const std::vector<TensorPtr> h = Linear::forward_many(x, {W_qkv, W_gate});
  const std::vector<real1> qkv = to_heap(h[0U]);
  const std::vector<real1> gate = to_heap(h[1U]);
  // (These two have element (b, t, h) at h + num_value_heads * (b + B * t).)
  const std::vector<real1> xv = to_heap(x);
  const std::vector<real1> beta = W_beta->forward_small(xv.data(), rows);
  const std::vector<real1> alpha = W_alpha->forward_small(xv.data(), rows);
  const std::vector<real1> cw = to_heap(conv);
  const std::vector<real1> a_bias = to_heap(alpha_bias);
  const std::vector<real1> a_log = to_heap(alpha_log);
  const std::vector<real1> nw = to_heap(norm);

  // The convolution, for one feature of one sequence
  const auto convolve = [&](const tcapint &b, const tcapint &j, real1 *in,
                            real1 *out, const tcapint &stride) {
    const real1 *state = conv_state.data() + (b * features + j) * history;
    std::copy(state, state + history, in);
    for (tcapint t = 0U; t < T; ++t) {
      in[history + t] = qkv[b + B * (t + T * j)];
    }
    const real1 *w = cw.data() + j * conv_size;
    for (tcapint t = 0U; t < T; ++t) {
      real1 sum = ZERO_R1;
      for (tcapint i = 0U; i < conv_size; ++i) {
        sum += w[i] * in[t + i];
      }
      out[t * stride] = silu(sum);
    }
  };

  const real1 q_scale = (real1)(ONE_R1_F / std::sqrt((real1_f)key_dim));
  const tcapint heads_per_key = num_value_heads / num_key_heads;
  const bool is_sigmoid = is_sigmoid_gate();
  std::vector<real1> out(rows * out_features);

  // One value head of one sequence. (These are all independent.)
  const auto run_head = [&](const tcapint &b, const tcapint &h) {
    std::vector<real1> in(history + T);
    std::vector<real1> q(T * key_dim), k(T * key_dim), v(T * value_dim);
    const tcapint kh = h / heads_per_key;
    for (tcapint j = 0U; j < key_dim; ++j) {
      const tcapint f = kh * key_dim + j;
      convolve(b, f, in.data(), q.data() + j, key_dim);
      convolve(b, num_key_heads * key_dim + f, in.data(), k.data() + j,
               key_dim);
    }
    for (tcapint j = 0U; j < value_dim; ++j) {
      convolve(b, 2U * num_key_heads * key_dim + h * value_dim + j, in.data(),
               v.data() + j, value_dim);
    }

    real1 *S = memory.data() + (b * num_value_heads + h) * memory_size;
    const real1_f rate = std::exp((real1_f)a_log[h]);
    std::vector<real1> y(value_dim);
    for (tcapint t = 0U; t < T; ++t) {
      real1 *qt = q.data() + t * key_dim;
      real1 *kt = k.data() + t * key_dim;
      real1 *vt = v.data() + t * value_dim;
      normalize(qt, key_dim);
      normalize(kt, key_dim);

      const tcapint r = h + num_value_heads * (b + B * t);
      const real1_f al = (real1_f)alpha[r] + (real1_f)a_bias[h];
      // softplus, without overflow
      const real1_f sp =
          std::max(al, ZERO_R1_F) + std::log1p(std::exp(-std::abs(al)));
      const real1 decay = (real1)std::exp(-rate * sp);
      const real1 lr = (real1)(ONE_R1_F / (ONE_R1_F + std::exp(-beta[r])));

      // Decay the memory, and read what it has for this key.
      std::fill(y.begin(), y.end(), ZERO_R1);
      recall(S, kt, decay, key_dim, value_dim, y.data());
      // Store the difference, and answer the query.
      for (tcapint j = 0U; j < value_dim; ++j) {
        vt[j] = lr * (vt[j] - y[j]);
        y[j] = ZERO_R1;
      }
      store(S, kt, vt, qt, q_scale, key_dim, value_dim, y.data());

      // Norm and output gate
      real1_f sqr = ZERO_R1_F;
      for (const real1 &e : y) {
        sqr += (real1_f)e * (real1_f)e;
      }
      const real1 s =
          (real1)(ONE_R1_F / std::sqrt(sqr / (real1_f)value_dim + eps));
      for (tcapint j = 0U; j < value_dim; ++j) {
        const tcapint i = b + B * (t + T * (h * value_dim + j));
        const real1 g = is_sigmoid
                            ? ONE_R1 / (ONE_R1 + (real1)std::exp(-gate[i]))
                            : silu(gate[i]);
        out[i] = s * nw[j] * y[j] * g;
      }
    }
  };

  const tcapint jobs = B * num_value_heads;
  dense_jobs(jobs, jobs * T * memory_size, [&](const tcapint &i) {
    run_head(i / num_value_heads, i % num_value_heads);
  });

  if (use_cache) {
    // Keep the last inputs of the convolution.
    for (tcapint b = 0U; b < B; ++b) {
      for (tcapint j = 0U; j < features; ++j) {
        real1 *state = conv_state.data() + (b * features + j) * history;
        for (tcapint i = 0U; i < history; ++i) {
          state[i] = ((i + T) < history)
                         ? state[i + T]
                         : qkv[b + B * ((i + T - history) + T * j)];
        }
      }
    }
    cache_len += T;
  } else {
    reset_cache();
  }

  return W_o->forward(
      std::make_shared<Tensor>(out, std::vector<tcapint>{B, T, out_features}));
}

// ---------------------------------------------------------------------------
// Training
// ---------------------------------------------------------------------------
namespace {
// The sizes and inputs of one forward pass, from the start of a sequence.
// (Element (b, t, j) of each projection is at b + B * (t + T * j).)
struct DeltaNetPass {
  tcapint B, T, key_heads, value_heads, key_dim, value_dim, conv_size;
  real1_f eps;
  bool is_sigmoid;
  std::vector<real1> qkv, gate, beta, alpha, conv, alpha_bias, alpha_log, norm;

  tcapint at(const tcapint &b, const tcapint &t, const tcapint &j) const {
    return b + B * (t + T * j);
  }
  // Feature j, of queries (0) or keys (1) or values (2), for value head h
  tcapint feature(const int &part, const tcapint &h, const tcapint &j) const {
    if (part == 2) {
      return 2U * key_heads * key_dim + h * value_dim + j;
    }
    return ((part ? key_heads : 0U) + h / (value_heads / key_heads)) * key_dim +
           j;
  }
};

// All that the gradient needs of queries, keys, or values, for one head
struct DeltaNetRows {
  tcapint dim;
  std::vector<real1> raw;    // the output of the convolution, [dim, T]
  std::vector<real1> v;      // after SiLU, and after normalize()
  std::vector<real1> scales; // of normalize()

  DeltaNetRows(const DeltaNetPass &p, const int &part, const tcapint &b,
               const tcapint &h)
      : dim((part == 2) ? p.value_dim : p.key_dim), raw(p.T * dim, ZERO_R1),
        v(p.T * dim) {
    for (tcapint j = 0U; j < dim; ++j) {
      const tcapint f = p.feature(part, h, j);
      const real1 *w = p.conv.data() + f * p.conv_size;
      for (tcapint t = 0U; t < p.T; ++t) {
        real1 sum = ZERO_R1;
        // (Weight (conv_size - 1 - i) is for the token i before this one.)
        for (tcapint i = 0U; (i < p.conv_size) && (i <= t); ++i) {
          sum += w[p.conv_size - 1U - i] * p.qkv[p.at(b, t - i, f)];
        }
        raw[j + t * dim] = sum;
        v[j + t * dim] = silu(sum);
      }
    }
    if (part == 2) {
      return;
    }
    scales.resize(p.T);
    for (tcapint t = 0U; t < p.T; ++t) {
      real1 *r = v.data() + t * dim;
      scales[t] =
          (real1)(ONE_R1_F / std::sqrt((real1_f)dense_dot(r, r, dim) + 1e-6f));
      for (tcapint j = 0U; j < dim; ++j) {
        r[j] *= scales[t];
      }
    }
  }

  // From the gradient of "v" to that of the input of the convolution, and of
  // its weights
  void backward(const DeltaNetPass &p, const int &part, const tcapint &b,
                const tcapint &h, std::vector<real1> &d, real1 *d_qkv,
                real1 *d_conv) const {
    for (tcapint t = 0U; t < p.T; ++t) {
      real1 *dt = d.data() + t * dim;
      if (part != 2) {
        const real1 *vt = v.data() + t * dim;
        const real1 along = dense_dot(dt, vt, dim);
        for (tcapint j = 0U; j < dim; ++j) {
          dt[j] = scales[t] * (dt[j] - along * vt[j]);
        }
      }
      for (tcapint j = 0U; j < dim; ++j) {
        dt[j] *= dense_silu_slope(raw[j + t * dim]);
      }
    }
    for (tcapint j = 0U; j < dim; ++j) {
      const tcapint f = p.feature(part, h, j);
      const real1 *w = p.conv.data() + f * p.conv_size;
      for (tcapint t = 0U; t < p.T; ++t) {
        const real1 g = d[j + t * dim];
        for (tcapint i = 0U; (i < p.conv_size) && (i <= t); ++i) {
          const tcapint c = p.conv_size - 1U - i;
          if (d_conv) {
            d_conv[c + f * p.conv_size] += g * p.qkv[p.at(b, t - i, f)];
          }
          if (d_qkv) {
            d_qkv[p.at(b, t - i, f)] += g * w[c];
          }
        }
      }
    }
  }
};

// One value head of one sequence
struct DeltaNetHead {
  const DeltaNetPass &p;
  tcapint b, h;
  DeltaNetRows q, k, v;
  std::vector<real1> softplus, decay, lr;
  real1 q_scale;

  DeltaNetHead(const DeltaNetPass &p_, const tcapint &b_, const tcapint &h_)
      : p(p_), b(b_), h(h_), q(p_, 0, b_, h_), k(p_, 1, b_, h_),
        v(p_, 2, b_, h_), softplus(p_.T), decay(p_.T), lr(p_.T),
        q_scale((real1)(ONE_R1_F / std::sqrt((real1_f)p_.key_dim))) {
    const real1_f rate = std::exp((real1_f)p.alpha_log[h]);
    for (tcapint t = 0U; t < p.T; ++t) {
      const real1_f a =
          (real1_f)p.alpha[p.at(b, t, h)] + (real1_f)p.alpha_bias[h];
      const real1_f sp =
          std::max(a, ZERO_R1_F) + std::log1p(std::exp(-std::abs(a)));
      softplus[t] = (real1)sp;
      decay[t] = (real1)std::exp(-rate * sp);
      lr[t] = dense_sigmoid(p.beta[p.at(b, t, h)]);
    }
  }

  // One token: "u" is set to what is stored (without its key), and "y" to the
  // answer to the query.
  void step(const tcapint &t, real1 *S, real1 *u, real1 *y) const {
    const real1 *kt = k.v.data() + t * p.key_dim;
    const real1 *vt = v.v.data() + t * p.value_dim;
    std::fill(u, u + p.value_dim, ZERO_R1);
    recall(S, kt, decay[t], p.key_dim, p.value_dim, u);
    for (tcapint j = 0U; j < p.value_dim; ++j) {
      u[j] = lr[t] * (vt[j] - u[j]);
    }
    std::fill(y, y + p.value_dim, ZERO_R1);
    store(S, kt, u, q.v.data() + t * p.key_dim, q_scale, p.key_dim, p.value_dim,
          y);
  }

  real1 gate(const real1 &g) const {
    return p.is_sigmoid ? dense_sigmoid(g) : silu(g);
  }
  real1 norm_scale(const real1 *y) const {
    return (real1)(ONE_R1_F / std::sqrt((real1_f)dense_dot(y, y, p.value_dim) /
                                            (real1_f)p.value_dim +
                                        p.eps));
  }

  void forward(std::vector<real1> &out) const {
    std::vector<real1> S(p.key_dim * p.value_dim, ZERO_R1);
    std::vector<real1> u(p.value_dim), y(p.value_dim);
    for (tcapint t = 0U; t < p.T; ++t) {
      step(t, S.data(), u.data(), y.data());
      const real1 s = norm_scale(y.data());
      for (tcapint j = 0U; j < p.value_dim; ++j) {
        const tcapint i = p.at(b, t, h * p.value_dim + j);
        out[i] = s * p.norm[j] * y[j] * gate(p.gate[i]);
      }
    }
  }

  // "dx" is in the order of the inputs in forward_train(). (Other heads add to
  // the same gradients, which is what the mutex is for.)
  void backward(const std::vector<real1> &dy, const std::vector<real1 *> &dx,
                std::mutex &mtx) const {
    const tcapint kd = p.key_dim;
    const tcapint vd = p.value_dim;
    const tcapint T = p.T;
    const size_t size = kd * vd;
    // The gradient runs from the last token to the first, and it needs the
    // memory at every token. So, first keep every "stride"-th one, and then
    // repeat the tokens between two of these.
    const tcapint stride =
        std::max((tcapint)1U, (tcapint)std::ceil(std::sqrt((real1_f)T)));
    std::vector<real1> kept(((T + stride - 1U) / stride) * size);
    std::vector<real1> S(size, ZERO_R1), u(stride * vd), y(stride * vd);
    for (tcapint t = 0U; t < T; ++t) {
      if (!(t % stride)) {
        std::copy(S.begin(), S.end(), kept.begin() + (t / stride) * size);
      }
      step(t, S.data(), u.data(), y.data());
    }

    std::vector<real1> dq(T * kd, ZERO_R1), dk(T * kd, ZERO_R1);
    std::vector<real1> dv(T * vd, ZERO_R1), d_norm(vd, ZERO_R1);
    std::vector<real1> d_gate(T * vd), d_beta(T), d_alpha(T);
    real1_f d_bias = ZERO_R1_F, d_log = ZERO_R1_F;
    const real1 rate = (real1)std::exp((real1_f)p.alpha_log[h]);

    // The memory before each token of a part, and after the last one
    std::vector<real1> all((stride + 1U) * size);
    std::vector<real1> A(size, ZERO_R1); // the gradient of the memory
    std::vector<real1> e(vd), a(vd);
    for (tcapint end = T; end > 0U;) {
      const tcapint begin = ((end - 1U) / stride) * stride;
      std::copy(kept.begin() + (begin / stride) * size,
                kept.begin() + (begin / stride + 1U) * size, all.begin());
      for (tcapint t = begin; t < end; ++t) {
        real1 *next = all.data() + (t - begin + 1U) * size;
        std::copy(next - size, next, next);
        step(t, next, u.data() + (t - begin) * vd, y.data() + (t - begin) * vd);
      }
      for (tcapint t = end; t-- > begin;) {
        const real1 *before = all.data() + (t - begin) * size;
        const real1 *after = before + size;
        const real1 *ut = u.data() + (t - begin) * vd;
        const real1 *yt = y.data() + (t - begin) * vd;
        const real1 *qt = q.v.data() + t * kd;
        const real1 *kt = k.v.data() + t * kd;
        const real1 *vt = v.v.data() + t * vd;

        // Output gate and norm
        const real1 s = norm_scale(yt);
        for (tcapint j = 0U; j < vd; ++j) {
          const tcapint i = p.at(b, t, h * vd + j);
          const real1 g = p.gate[i];
          const real1 r = dy[i] * s * yt[j];
          const real1 gv = gate(g);
          d_gate[j + t * vd] =
              r * p.norm[j] *
              (p.is_sigmoid ? (gv * (ONE_R1 - gv)) : dense_silu_slope(g));
          d_norm[j] += r * gv;
          e[j] = dy[i] * p.norm[j] * gv;
        }
        const real1 along = dense_dot(e.data(), yt, vd) * s * s / (real1)vd;
        for (tcapint j = 0U; j < vd; ++j) {
          e[j] = s * (e[j] - along * yt[j]);
        }

        // y = q S
        std::fill(a.begin(), a.end(), ZERO_R1);
        for (tcapint i = 0U; i < kd; ++i) {
          real1 *Ai = A.data() + i * vd;
          dq[i + t * kd] = q_scale * dense_dot(after + i * vd, e.data(), vd);
          dense_axpy(q_scale * qt[i], e.data(), Ai, vd);
          dense_axpy(kt[i], Ai, a.data(), vd);
        }

        // S = d S + k u, where u = lr (v - k d S): "a" is the gradient of u.
        const real1 d = decay[t];
        real1_f d_lr = ZERO_R1_F, d_decay = ZERO_R1_F;
        std::vector<real1> &recalled = e; // k d S
        std::fill(recalled.begin(), recalled.end(), ZERO_R1);
        for (tcapint i = 0U; i < kd; ++i) {
          dense_axpy(d * kt[i], before + i * vd, recalled.data(), vd);
        }
        for (tcapint j = 0U; j < vd; ++j) {
          d_lr += (real1_f)(a[j] * (vt[j] - recalled[j]));
          a[j] *= lr[t];
          dv[j + t * vd] = a[j];
        }
        for (tcapint i = 0U; i < kd; ++i) {
          real1 *Ai = A.data() + i * vd;
          const real1 *Si = before + i * vd;
          dk[i + t * kd] =
              dense_dot(Ai, ut, vd) - d * dense_dot(Si, a.data(), vd);
          dense_axpy(-kt[i], a.data(), Ai, vd);
          d_decay += (real1_f)dense_dot(Ai, Si, vd);
          for (tcapint j = 0U; j < vd; ++j) {
            Ai[j] *= d;
          }
        }
        d_beta[t] = (real1)d_lr * lr[t] * (ONE_R1 - lr[t]);
        const real1_f c = -d_decay * (real1_f)(d * rate);
        d_log += c * (real1_f)softplus[t];
        d_alpha[t] =
            (real1)c * dense_sigmoid(p.alpha[p.at(b, t, h)] + p.alpha_bias[h]);
        d_bias += (real1_f)d_alpha[t];
      }
      end = begin;
    }

    const std::lock_guard<std::mutex> lock(mtx);
    q.backward(p, 0, b, h, dq, dx[0U], dx[4U]);
    k.backward(p, 1, b, h, dk, dx[0U], dx[4U]);
    v.backward(p, 2, b, h, dv, dx[0U], dx[4U]);
    for (tcapint t = 0U; t < T; ++t) {
      for (tcapint j = 0U; dx[1U] && (j < vd); ++j) {
        dx[1U][p.at(b, t, h * vd + j)] += d_gate[j + t * vd];
      }
      if (dx[2U]) {
        dx[2U][p.at(b, t, h)] += d_beta[t];
      }
      if (dx[3U]) {
        dx[3U][p.at(b, t, h)] += d_alpha[t];
      }
    }
    if (dx[5U]) {
      dx[5U][h] += (real1)d_bias;
    }
    if (dx[6U]) {
      dx[6U][h] += (real1)d_log;
    }
    for (tcapint j = 0U; dx[7U] && (j < vd); ++j) {
      dx[7U][j] += d_norm[j];
    }
  }
};
} // namespace

TensorPtr GatedDeltaNet::forward_train(const TensorPtr &x) {
  const tcapint B = x->shape[0U];
  const tcapint T = x->shape[1U];
  const tcapint out_features = num_value_heads * value_dim;
  const std::vector<TensorPtr> inputs{W_qkv->forward(x),
                                      W_gate->forward(x),
                                      W_beta->forward(x),
                                      W_alpha->forward(x),
                                      conv,
                                      alpha_bias,
                                      alpha_log,
                                      norm};
  const std::shared_ptr<const DeltaNetPass> p =
      std::make_shared<DeltaNetPass>(DeltaNetPass{
          B, T, num_key_heads, num_value_heads, key_dim, value_dim, conv_size,
          eps, is_sigmoid_gate(), to_heap(inputs[0U]), to_heap(inputs[1U]),
          to_heap(inputs[2U]), to_heap(inputs[3U]), to_heap(inputs[4U]),
          to_heap(inputs[5U]), to_heap(inputs[6U]), to_heap(inputs[7U])});

  const tcapint jobs = B * num_value_heads;
  const tcapint work = jobs * T * key_dim * value_dim;
  std::vector<real1> out(B * T * out_features);
  dense_jobs(jobs, work, [&](const tcapint &i) {
    DeltaNetHead(*p, i / p->value_heads, i % p->value_heads).forward(out);
  });

  return W_o->forward(
      dense_result(out, std::vector<tcapint>{B, T, out_features}, inputs,
                   [p, jobs, work](const std::vector<real1> &dy,
                                   const std::vector<real1 *> &dx) {
                     std::mutex mtx;
                     dense_jobs(jobs, 4U * work, [&](const tcapint &i) {
                       DeltaNetHead(*p, i / p->value_heads, i % p->value_heads)
                           .backward(dy, dx, mtx);
                     });
                   }));
}

void GatedDeltaNet::save(std::ostream &os) const {
  Module::save(os);
  Serializer::write_tcapint(os, d_model);
  Serializer::write_tcapint(os, num_key_heads);
  Serializer::write_tcapint(os, num_value_heads);
  Serializer::write_tcapint(os, key_dim);
  Serializer::write_tcapint(os, value_dim);
  Serializer::write_tcapint(os, conv_size);
  Serializer::write_real1_f(os, eps);
  Serializer::write_bool(os, use_cache);
  W_qkv->save(os);
  W_gate->save(os);
  W_beta->save(os);
  W_alpha->save(os);
  W_o->save(os);
  conv->save(os);
  alpha_bias->save(os);
  alpha_log->save(os);
  norm->save(os);
}

ModulePtr GatedDeltaNet::load_delta_net(std::istream &is) {
  GatedDeltaNetPtr m = std::make_shared<GatedDeltaNet>();
  Serializer::read_tcapint(is, m->d_model);
  Serializer::read_tcapint(is, m->num_key_heads);
  Serializer::read_tcapint(is, m->num_value_heads);
  Serializer::read_tcapint(is, m->key_dim);
  Serializer::read_tcapint(is, m->value_dim);
  Serializer::read_tcapint(is, m->conv_size);
  Serializer::read_real1_f(is, m->eps);
  Serializer::read_bool(is, m->use_cache);
  m->check();
  for (LinearPtr *l :
       {&(m->W_qkv), &(m->W_gate), &(m->W_beta), &(m->W_alpha), &(m->W_o)}) {
    *l = std::dynamic_pointer_cast<Linear>(Module::load(is));
  }
  m->conv = Parameter::load(is);
  m->alpha_bias = Parameter::load(is);
  m->alpha_log = Parameter::load(is);
  m->norm = Parameter::load(is);

  return m;
}
} // namespace Weed
