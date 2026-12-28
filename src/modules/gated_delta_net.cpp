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
#include "common/parallel_for.hpp"
#include "common/serializer.hpp"
#include "common/simd_clones.hpp"
#include "ops/dense.hpp"
#include "storage/all_storage.hpp"

#include <algorithm>
#include <cmath>
#if WEED_ENABLE_PTHREAD
#include <future>
#endif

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
  if (x->requires_grad || conv->requires_grad) {
    throw std::domain_error("GatedDeltaNet is only for inference!");
  }
  if ((x->shape.size() != 3U) || (x->shape[2U] != d_model)) {
    throw std::invalid_argument(
        "GatedDeltaNet input must have shape [batch, tokens, d_model]!");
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
  const auto run = [&](const tcapint begin, const tcapint end) {
    for (tcapint i = begin; i < end; ++i) {
      run_head(i / num_value_heads, i % num_value_heads);
    }
  };
#if WEED_ENABLE_PTHREAD
  const tcapint MIN_WORK = 1U << 18U;
  const tcapint threads =
      std::min(std::min((tcapint)pfControl.GetNumCores(), jobs),
               (tcapint)(jobs * T * memory_size) / MIN_WORK);
  std::vector<std::future<void>> futures;
  const tcapint stride =
      (threads > 1U) ? ((jobs + threads - 1U) / threads) : jobs;
  for (tcapint i = stride; i < jobs; i += stride) {
    futures.push_back(
        std::async(std::launch::async, run, i, std::min(i + stride, jobs)));
  }
  run(0U, stride);
  for (std::future<void> &f : futures) {
    f.get();
  }
#else
  run(0U, jobs);
#endif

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
