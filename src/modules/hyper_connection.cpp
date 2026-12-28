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

#include "modules/hyper_connection.hpp"
#include "common/serializer.hpp"
#include "modules/quantized_linear.hpp"
#include "ops/dense.hpp"
#include "ops/dense_grad.hpp"

#include <cmath>

namespace Weed {
HyperConnection::HyperConnection(const tcapint &d_model_,
                                 const tcapint &streams_, const tcapint &rank,
                                 const bool &is_injecting, const real1_f &eps_)
    : Module(HYPER_CONNECTION_T), d_model(d_model_), streams(streams_),
      eps(eps_) {
  const tcapint width = streams * d_model;
  norm = std::make_shared<Parameter>(std::vector<real1>(width, ONE_R1),
                                     std::vector<tcapint>{width});
  W_down = std::make_shared<Linear>(width, rank, false);
  W_up = std::make_shared<Linear>(rank, width, false);
  if (is_injecting) {
    W_inject = std::make_shared<Linear>(width, streams, false);
  }
  check();
}

void HyperConnection::check() const {
  if (!d_model || !streams || (W_down->in_features != streams * d_model) ||
      (W_up->in_features != W_down->out_features) ||
      (W_up->out_features != streams * d_model)) {
    throw std::invalid_argument("HyperConnection size mismatch!");
  }
}

std::vector<ParameterPtr> HyperConnection::parameters() {
  std::vector<ParameterPtr> out{norm};
  for (const LinearPtr &l : {W_down, W_up, W_inject}) {
    if (l) {
      const std::vector<ParameterPtr> p = l->parameters();
      out.insert(out.end(), p.begin(), p.end());
    }
  }

  return out;
}

void HyperConnection::convert_weights(WeightFormat &f) {
  // (W_inject is tiny.)
  convert_linear(W_down, f);
  convert_linear(W_up, f);
  check();
}

std::vector<real1> HyperConnection::mix(const std::vector<real1> &x,
                                        const tcapint &rows,
                                        std::vector<real1> *inject) const {
  const tcapint width = streams * d_model;
  const std::vector<real1> nw = to_heap(norm);
  std::vector<real1> n(rows * width);
  for (tcapint s = 0U; s < streams; ++s) {
    const tcapint o = s * d_model;
    dense_rms_norm(x.data() + o * rows, nw.data() + o, rows, d_model, eps,
                   n.data() + o * rows);
  }

  const auto product = [&rows](const LinearPtr &l,
                               const std::vector<real1> &v) {
    // These are small, and there are several of them in each layer, one after
    // the other. So, for a few tokens, the CPU is done before a GPU could
    // answer.
    constexpr tcapint MAX_CPU_ROWS = 8U;
    if ((l->mtype == QUANTIZED_LINEAR_T) && (rows <= MAX_CPU_ROWS)) {
      return static_cast<const QuantizedLinear *>(l.get())->forward_on_cpu(
          v, rows);
    }

    return to_heap(l->forward(std::make_shared<Tensor>(
        v, std::vector<tcapint>{rows, l->in_features}, false, DeviceTag::CPU)));
  };
  const real1 share = ONE_R1 / (real1)streams;
  std::vector<real1> h = product(W_down, n);
  for (real1 &v : h) {
    v *= share;
    v /= ONE_R1 + (real1)std::exp(-v);
  }
  h = product(W_up, h);
  if (inject) {
    if (!W_inject) {
      throw std::domain_error("This HyperConnection only mixes!");
    }
    *inject = W_inject->forward_small(n.data(), rows);
    for (real1 &v : *inject) {
      v *= share;
    }
    dense_sigmoid(inject->data(), inject->size());
    for (real1 &v : *inject) {
      v *= (real1)2;
    }
  }
  dense_gate(n.data(), h.data(), n.size());

  std::vector<real1> out(rows * d_model, ZERO_R1);
  for (tcapint s = 0U; s < streams; ++s) {
    dense_axpy(share, n.data() + s * out.size(), out.data(), out.size());
  }

  return out;
}

void HyperConnection::add_to(std::vector<real1> &x, const std::vector<real1> &y,
                             const std::vector<real1> &inject,
                             const tcapint &rows) const {
  for (tcapint s = 0U; s < streams; ++s) {
    real1 *xs = x.data() + s * y.size();
    if (rows == 1U) {
      dense_axpy(inject[s], y.data(), xs, d_model);
      continue;
    }
    for (tcapint j = 0U; j < d_model; ++j) {
      for (tcapint r = 0U; r < rows; ++r) {
        xs[r + j * rows] += inject[s + streams * r] * y[r + j * rows];
      }
    }
  }
}

TensorPtr HyperConnection::mix_result(const TensorPtr &x,
                                      TensorPtr *inject) const {
  const TensorPtr n = dense_rms_norm_result(x, norm, streams, eps);
  const real1 share = ONE_R1 / (real1)streams;

  const TensorPtr down = W_down->forward(n);
  const std::vector<real1> dv = to_heap(down);
  std::vector<real1> h(dv.size());
  for (size_t i = 0U; i < h.size(); ++i) {
    const real1 v = share * dv[i];
    h[i] = v * dense_sigmoid(v);
  }
  const TensorPtr up = W_up->forward(dense_result(
      h, down->shape, {down},
      [dv, share](const std::vector<real1> &dy,
                  const std::vector<real1 *> &dx) {
        for (size_t i = 0U; i < dy.size(); ++i) {
          dx[0U][i] += share * dy[i] * dense_silu_slope(share * dv[i]);
        }
      }));

  if (inject) {
    if (!W_inject) {
      throw std::domain_error("This HyperConnection only mixes!");
    }
    *inject = W_inject->forward(n);
  }

  const std::vector<real1> nv = to_heap(n);
  std::vector<real1> gate = to_heap(up);
  dense_sigmoid(gate.data(), gate.size());
  const size_t size = nv.size() / streams;
  std::vector<real1> out(size, ZERO_R1);
  for (size_t i = 0U; i < nv.size(); ++i) {
    out[i % size] += share * gate[i] * nv[i];
  }
  std::vector<tcapint> shape = x->shape;
  shape.back() = d_model;

  return dense_result(
      out, shape, {n, up},
      [=](const std::vector<real1> &dy, const std::vector<real1 *> &dx) {
        for (size_t i = 0U; i < nv.size(); ++i) {
          const real1 g = share * gate[i] * dy[i % size];
          if (dx[0U]) {
            dx[0U][i] += g;
          }
          if (dx[1U]) {
            dx[1U][i] += g * (ONE_R1 - gate[i]) * nv[i];
          }
        }
      });
}

TensorPtr HyperConnection::add_result(const TensorPtr &x, const TensorPtr &y,
                                      const TensorPtr &inject) const {
  const std::vector<real1> yv = to_heap(y);
  std::vector<real1> out = to_heap(x);
  // Element (row r, stream s)
  std::vector<real1> gate = to_heap(inject);
  for (real1 &v : gate) {
    v /= (real1)streams;
  }
  dense_sigmoid(gate.data(), gate.size());
  const size_t rows = yv.size() / d_model;
  for (size_t i = 0U; i < out.size(); ++i) {
    const size_t s = i / yv.size();
    out[i] += (real1)2 * gate[i % rows + s * rows] * yv[i % yv.size()];
  }
  const real1 share = ONE_R1 / (real1)streams;

  return dense_result(
      out, x->shape, {x, y, inject},
      [=](const std::vector<real1> &dy, const std::vector<real1 *> &dx) {
        for (size_t i = 0U; i < dy.size(); ++i) {
          const size_t k = i % yv.size();
          const size_t r = i % rows + (i / yv.size()) * rows;
          const real1 g = (real1)2 * gate[r] * dy[i];
          if (dx[0U]) {
            dx[0U][i] += dy[i];
          }
          if (dx[1U]) {
            dx[1U][k] += g;
          }
          if (dx[2U]) {
            dx[2U][r] += share * (ONE_R1 - gate[r]) * g * yv[k];
          }
        }
      });
}

TensorPtr HyperConnection::forward(const TensorPtr x) {
  if (x->shape.empty() || (x->shape.back() != (streams * d_model))) {
    throw std::invalid_argument(
        "HyperConnection input must have streams * d_model features!");
  }
  if (x->requires_grad || norm->requires_grad) {
    return mix_result(x, nullptr);
  }
  std::vector<tcapint> shape = x->shape;
  shape.back() = d_model;
  const std::vector<real1> v = to_heap(x);

  return std::make_shared<Tensor>(
      mix(v, v.size() / (streams * d_model), nullptr), shape, false,
      DeviceTag::CPU);
}

void HyperConnection::save(std::ostream &os) const {
  Module::save(os);
  Serializer::write_tcapint(os, d_model);
  Serializer::write_tcapint(os, streams);
  Serializer::write_real1_f(os, eps);
  norm->save(os);
  W_down->save(os);
  W_up->save(os);
  Serializer::write_bool(os, !!W_inject);
  if (W_inject) {
    W_inject->save(os);
  }
}

HyperConnectionPtr HyperConnection::load_hyper(std::istream &is) {
  HyperConnectionPtr m = std::make_shared<HyperConnection>();
  Serializer::read_tcapint(is, m->d_model);
  Serializer::read_tcapint(is, m->streams);
  Serializer::read_real1_f(is, m->eps);
  m->norm = Parameter::load(is);
  m->W_down = std::dynamic_pointer_cast<Linear>(Module::load(is));
  m->W_up = std::dynamic_pointer_cast<Linear>(Module::load(is));
  bool is_injecting;
  Serializer::read_bool(is, is_injecting);
  if (is_injecting) {
    m->W_inject = std::dynamic_pointer_cast<Linear>(Module::load(is));
  }
  m->check();

  return m;
}
} // namespace Weed
