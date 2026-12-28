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
#include "ops/dense_grad.hpp"
#include "autograd/node.hpp"
#include "common/simd_clones.hpp"
#include "ops/dense.hpp"
#include "ops/in_place.hpp"
#include "storage/all_storage.hpp"

#include <algorithm>
#include <cmath>

namespace Weed {
TensorPtr dense_result(const std::vector<real1> &values,
                       const std::vector<tcapint> &shape,
                       const std::vector<TensorPtr> &inputs,
                       const DenseBackward &backward) {
  std::vector<TensorPtr> parents;
  for (const TensorPtr &x : inputs) {
    if (x->requires_grad) {
      if (x->storage->dtype != DType::REAL) {
        throw std::invalid_argument("dense_result() is only for real inputs!");
      }
      parents.push_back(x);
    }
  }
  TensorPtr out =
      std::make_shared<Tensor>(values, shape, !parents.empty(), DeviceTag::CPU);
  if (parents.empty()) {
    return out;
  }

  out->make_gradient();
  out->grad_node = std::make_shared<Node>(parents, [inputs, out, backward]() {
    const std::vector<real1> dy = to_heap(out->grad);
    std::vector<std::vector<real1>> copies(inputs.size());
    std::vector<real1 *> dx(inputs.size(), nullptr);
    for (size_t i = 0U; i < inputs.size(); ++i) {
      if (!inputs[i]->requires_grad) {
        continue;
      }
      dx[i] = dense_data(inputs[i]->grad);
      if (!dx[i]) {
        copies[i].assign(inputs[i]->grad->get_broadcast_size(), ZERO_R1);
        dx[i] = copies[i].data();
      }
    }
    backward(dy, dx);
    for (size_t i = 0U; i < inputs.size(); ++i) {
      if (copies[i].empty()) {
        continue;
      }
      // (This gradient isn't plain general heap.)
      const TensorPtr &grad = inputs[i]->grad;
      const TensorPtr g = std::make_shared<Tensor>(copies[i], grad->shape,
                                                   false, DeviceTag::CPU)
                              ->cast(grad->storage->device);
      Weed::add_in_place(*grad, *g);
    }
  });

  return out;
}

TensorPtr dense_rms_norm_result(const TensorPtr &x, const TensorPtr &weight,
                                const tcapint &parts, const real1_f &eps) {
  const tcapint width = x->shape.back();
  const tcapint rows = x->get_broadcast_size() / width;
  const tcapint d = width / parts;
  const std::vector<real1> v = to_heap(x);
  const std::vector<real1> w = to_heap(weight);
  std::vector<real1> out(v.size());
  for (tcapint s = 0U; s < parts; ++s) {
    dense_rms_norm(v.data() + s * d * rows, w.data() + s * d, rows, d, eps,
                   out.data() + s * d * rows);
  }

  return dense_result(
      out, x->shape, {x, weight},
      [=](const std::vector<real1> &dy, const std::vector<real1 *> &dx) {
        // y = w x c, where c = 1 / sqrt(mean(x^2) + eps)
        for (tcapint s = 0U; s < parts; ++s) {
          const size_t o = s * d * rows;
          std::vector<real1> c(rows, ZERO_R1), dot(rows, ZERO_R1);
          for (tcapint j = 0U; j < d; ++j) {
            const real1 *xj = v.data() + o + j * rows;
            for (tcapint r = 0U; r < rows; ++r) {
              c[r] += xj[r] * xj[r];
            }
          }
          for (real1 &e : c) {
            e = (real1)(ONE_R1_F /
                        std::sqrt((real1_f)e / (real1_f)d + (real1_f)eps));
          }
          for (tcapint j = 0U; j < d; ++j) {
            const real1 *xj = v.data() + o + j * rows;
            const real1 *dj = dy.data() + o + j * rows;
            const real1 wj = w[s * d + j];
            real1 sum = ZERO_R1;
            for (tcapint r = 0U; r < rows; ++r) {
              const real1 p = dj[r] * xj[r] * c[r];
              sum += p;
              dot[r] += wj * p;
            }
            if (dx[1U]) {
              dx[1U][s * d + j] += sum;
            }
          }
          if (!dx[0U]) {
            continue;
          }
          for (tcapint r = 0U; r < rows; ++r) {
            dot[r] *= c[r] * c[r] / (real1)d;
          }
          for (tcapint j = 0U; j < d; ++j) {
            const real1 *xj = v.data() + o + j * rows;
            const real1 *dj = dy.data() + o + j * rows;
            real1 *g = dx[0U] + o + j * rows;
            const real1 wj = w[s * d + j];
            for (tcapint r = 0U; r < rows; ++r) {
              g[r] += wj * dj[r] * c[r] - dot[r] * xj[r];
            }
          }
        }
      });
}

TensorPtr dense_cross_entropy(const TensorPtr &logits,
                              const std::vector<symint> &targets) {
  const size_t T = targets.size();
  const size_t V = logits->shape.back();
  if (!T || (logits->get_broadcast_size() != (T * V))) {
    throw std::invalid_argument(
        "Cross-entropy loss needs one target for each row!");
  }
  // Each row of softmax(logits), one after the other
  const std::shared_ptr<std::vector<real1>> p =
      std::make_shared<std::vector<real1>>(to_heap(logits));
  std::vector<real1> loss(T);
  {
    // (Logits have their rows interleaved.)
    std::vector<real1> rows(T * V);
    dense_jobs(T, T * V, [&](const tcapint &t) {
      real1 *y = rows.data() + t * V;
      for (size_t j = 0U; j < V; ++j) {
        y[j] = (*p)[t + j * T];
      }
      const symint id = targets[t];
      if ((id < 0) || ((size_t)id >= V)) {
        throw std::invalid_argument("Target ID is outside of the vocabulary!");
      }
      const real1 top = *std::max_element(y, y + V);
      const real1_f l = (real1_f)(y[id] - top);
      double sum = 0.0;
      for (size_t j = 0U; j < V; ++j) {
        y[j] = (real1)std::exp(y[j] - top);
        sum += (double)y[j];
      }
      for (size_t j = 0U; j < V; ++j) {
        y[j] = (real1)((double)y[j] / sum);
      }
      loss[t] = (real1)((real1_f)std::log(sum) - l);
    });
    p->swap(rows);
  }
  double total = 0.0;
  for (const real1 &l : loss) {
    total += (double)l;
  }

  return dense_result(
      {(real1)(total / (double)T)}, std::vector<tcapint>{1U}, {logits},
      [p, targets, T, V](const std::vector<real1> &dy,
                         const std::vector<real1 *> &dx) {
        const real1 c = dy[0U] / (real1)T;
        dense_parts(V, [&](const size_t &begin, const size_t &end) {
          for (size_t t = 0U; t < T; ++t) {
            const real1 *y = p->data() + t * V;
            for (size_t j = begin; j < end; ++j) {
              dx[0U][t + j * T] += c * y[j];
            }
          }
        });
        for (size_t t = 0U; t < T; ++t) {
          dx[0U][t + targets[t] * T] -= c;
        }
      });
}

// The elements of a parameter, if it is as big as its gradient (or null)
static real1 *update_data(const TensorPtr &p, const size_t &size) {
  return (p->get_broadcast_size() == size) ? dense_view(*p) : nullptr;
}

WEED_SIMD_CLONES
static void adam_loop(real1 *x, const real1 *g, real1 *m, real1 *v,
                      const real1 rate, const real1 beta1, const real1 beta2,
                      const real1 c1, const real1 c2, const real1 eps,
                      const size_t n) {
  for (size_t i = 0U; i < n; ++i) {
    m[i] = beta1 * m[i] + (ONE_R1 - beta1) * g[i];
    v[i] = beta2 * v[i] + (ONE_R1 - beta2) * g[i] * g[i];
    x[i] -= rate * m[i] / (c1 * ((real1)std::sqrt(v[i] / c2) + eps));
  }
}

bool dense_sgd(const TensorPtr &p, const TensorPtr &grad, const real1 &rate) {
  const size_t n = grad->get_broadcast_size();
  real1 *x = update_data(p, n);
  const real1 *g = update_data(grad, n);
  if (!x || !g) {
    return false;
  }
  dense_parts(n, [&](const size_t &begin, const size_t &end) {
    dense_axpy(-rate, g + begin, x + begin, end - begin);
  });

  return true;
}

bool dense_adam(const TensorPtr &p, const TensorPtr &grad, const TensorPtr &m,
                const TensorPtr &v, const real1 &rate, const real1 &beta1,
                const real1 &beta2, const real1 &c1, const real1 &c2,
                const real1 &eps) {
  const size_t n = grad->get_broadcast_size();
  real1 *x = update_data(p, n);
  const real1 *g = update_data(grad, n);
  real1 *md = update_data(m, n);
  real1 *vd = update_data(v, n);
  if (!x || !g || !md || !vd) {
    return false;
  }
  dense_parts(n, [&](const size_t &begin, const size_t &end) {
    adam_loop(x + begin, g + begin, md + begin, vd + begin, rate, beta1, beta2,
              c1, c2, eps, end - begin);
  });

  return true;
}
} // namespace Weed
