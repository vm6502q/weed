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

#include "modules/mixture_of_experts.hpp"
#include "common/parallel_for.hpp"
#include "common/serializer.hpp"
#include "modules/quantized_linear.hpp"
#include "ops/dense.hpp"
#include "ops/dense_grad.hpp"
#include "storage/all_storage.hpp"

#include <algorithm>
#include <atomic>
#include <cmath>
#include <numeric>
#if WEED_ENABLE_PTHREAD
#include <future>
#endif

namespace Weed {
void MixtureOfExperts::_register() {
  if (!top_k || (top_k > experts.size())) {
    throw std::invalid_argument(
        "MixtureOfExperts must use between 1 and all of its experts!");
  }
  param_vector = router->parameters();
  if (shared_expert) {
    const std::vector<ParameterPtr> p = shared_gate->parameters();
    param_vector.insert(param_vector.end(), p.begin(), p.end());
  }
  std::vector<SwiGLUPtr> all = experts;
  if (shared_expert) {
    all.push_back(shared_expert);
  }
  for (const SwiGLUPtr &e : all) {
    const std::vector<ParameterPtr> p = e->parameters();
    param_vector.insert(param_vector.end(), p.begin(), p.end());
    for (const LinearPtr &l : {e->gate_proj, e->up_proj, e->down_proj}) {
      if (l->mtype == QUANTIZED_LINEAR_T) {
        // Each expert is small, and it gets few tokens, so the CPU is done
        // before a GPU could answer. This also leaves GPU memory for the dense
        // layers.
        static_cast<QuantizedLinear *>(l.get())->keep_on_cpu();
      }
    }
  }
}

void MixtureOfExperts::train() {
  router->train();
  if (shared_expert) {
    shared_gate->train();
    shared_expert->train();
  }
  for (const SwiGLUPtr &e : experts) {
    e->train();
  }
}
void MixtureOfExperts::eval() {
  router->eval();
  if (shared_expert) {
    shared_gate->eval();
    shared_expert->eval();
  }
  for (const SwiGLUPtr &e : experts) {
    e->eval();
  }
}
void MixtureOfExperts::migrate_cpu() {
  router->migrate_cpu();
  if (shared_expert) {
    shared_gate->migrate_cpu();
    shared_expert->migrate_cpu();
  }
  for (const SwiGLUPtr &e : experts) {
    e->migrate_cpu();
  }
}
void MixtureOfExperts::migrate_gpu() {
  router->migrate_gpu();
  if (shared_expert) {
    shared_gate->migrate_gpu();
    shared_expert->migrate_gpu();
  }
  for (const SwiGLUPtr &e : experts) {
    e->migrate_gpu();
  }
}

static bool is_quantized(const SwiGLU &e) {
  for (const LinearPtr &l : {e.gate_proj, e.up_proj, e.down_proj}) {
    if ((l->mtype != QUANTIZED_LINEAR_T) || l->bias) {
      return false;
    }
  }

  return true;
}

// The same as SwiGLU::forward(), for column-major [rows, hidden_size] input
static std::vector<real1> forward_quantized(const SwiGLU &e,
                                            const std::vector<real1> &x,
                                            const tcapint &rows) {
  const auto product = [&rows](const LinearPtr &l,
                               const std::vector<real1> &v) {
    return static_cast<const QuantizedLinear *>(l.get())->forward_on_thread(
        v, rows);
  };
  std::vector<real1> h = product(e.gate_proj, x);
  const std::vector<real1> up = product(e.up_proj, x);
  for (size_t i = 0U; i < h.size(); ++i) {
    h[i] *= up[i] / (ONE_R1 + (real1)std::exp(-h[i]));
  }

  return product(e.down_proj, h);
}

TensorPtr MixtureOfExperts::forward(const TensorPtr x) {
  const bool is_training = x->requires_grad || router->weight->requires_grad;
  const tcapint rows = x->get_broadcast_size() / hidden_size;
  const TensorPtr xc =
      Tensor::contiguous(Tensor::detach(x))->cast(DeviceTag::CPU);
  const CpuRealStorage &xs = *static_cast<CpuRealStorage *>(xc->storage.get());

  const tcapint count = experts.size();
  const std::vector<real1> logits =
      router->forward_small(&(xs.data.get()[xc->offset]), rows);

  Jobs jobs(count);
  std::vector<real1_f> p(count);
  std::vector<tcapint> order(count);
  for (tcapint m = 0U; m < rows; ++m) {
    for (tcapint e = 0U; e < count; ++e) {
      p[e] = (real1_f)logits[e + m * count];
    }
    const real1_f top = *std::max_element(p.begin(), p.end());
    real1_f total = ZERO_R1_F;
    for (real1_f &v : p) {
      v = std::exp(v - top);
      total += v;
    }
    std::iota(order.begin(), order.end(), 0U);
    std::partial_sort(order.begin(), order.begin() + top_k, order.end(),
                      [&p](const tcapint &a, const tcapint &b) {
                        return (p[a] != p[b]) ? (p[a] > p[b]) : (a < b);
                      });
    if (is_normalized) {
      total = ZERO_R1_F;
      for (tcapint k = 0U; k < top_k; ++k) {
        total += p[order[k]];
      }
    }
    for (tcapint k = 0U; k < top_k; ++k) {
      jobs[order[k]].emplace_back(m, (real1)(p[order[k]] / total));
    }
  }

  if (is_training) {
    return forward_train(x, jobs);
  }

  const auto gather = [&](const std::vector<std::pair<tcapint, real1>> &job) {
    const tcapint n = job.size();
    std::vector<real1> in(n * hidden_size);
    for (tcapint j = 0U; j < hidden_size; ++j) {
      for (tcapint i = 0U; i < n; ++i) {
        in[i + j * n] = xs[xc->offset + job[i].first + j * rows];
      }
    }

    return in;
  };

  std::vector<std::vector<real1>> results(count);
  std::vector<tcapint> quantized;
  for (tcapint e = 0U; e < count; ++e) {
    if (jobs[e].empty()) {
      continue;
    }
    if (is_quantized(*(experts[e]))) {
      quantized.push_back(e);
      continue;
    }
    const TensorPtr y =
        Tensor::contiguous(
            experts[e]->forward(std::make_shared<Tensor>(
                gather(jobs[e]),
                std::vector<tcapint>{(tcapint)jobs[e].size(), hidden_size})))
            ->cast(DeviceTag::CPU);
    const RealStorage &ys = *static_cast<RealStorage *>(y->storage.get());
    results[e].resize(y->get_broadcast_size());
    for (size_t i = 0U; i < results[e].size(); ++i) {
      results[e][i] = ys[y->offset + i];
    }
  }

  // Quantized experts are too small to split between many threads, so give
  // every thread whole experts, instead.
  std::atomic<size_t> next(0U);
  const auto run = [&]() {
    for (size_t q = next++; q < quantized.size(); q = next++) {
      const tcapint e = quantized[q];
      results[e] = forward_quantized(*(experts[e]), gather(jobs[e]),
                                     (tcapint)jobs[e].size());
    }
  };
#if WEED_ENABLE_PTHREAD
  std::vector<std::future<void>> futures;
  const size_t threads =
      std::min((size_t)pfControl.GetNumCores(), quantized.size());
  for (size_t t = 1U; t < threads; ++t) {
    futures.push_back(std::async(std::launch::async, run));
  }
  run();
  for (std::future<void> &f : futures) {
    f.get();
  }
#else
  run();
#endif

  std::vector<real1> out(rows * hidden_size, ZERO_R1);
  for (tcapint e = 0U; e < count; ++e) {
    const tcapint n = jobs[e].size();
    for (tcapint j = 0U; n && (j < hidden_size); ++j) {
      for (tcapint i = 0U; i < n; ++i) {
        out[jobs[e][i].first + j * rows] +=
            jobs[e][i].second * results[e][i + j * n];
      }
    }
  }

  const TensorPtr y = std::make_shared<Tensor>(out, x->shape);
  if (!shared_expert) {
    return y;
  }

  std::vector<real1> g =
      shared_gate->forward_small(&(xs.data.get()[xc->offset]), rows);
  for (real1 &v : g) {
    v = ONE_R1 / (ONE_R1 + (real1)std::exp(-v));
  }
  std::vector<tcapint> gate_shape = x->shape;
  gate_shape.back() = 1U;

  return y +
         std::make_shared<Tensor>(g, gate_shape) * shared_expert->forward(x);
}

TensorPtr MixtureOfExperts::forward_train(const TensorPtr &x,
                                          const Jobs &jobs) {
  const tcapint d = hidden_size;
  const tcapint rows = x->get_broadcast_size() / d;
  const tcapint count = experts.size();
  const std::vector<real1> xv = to_heap(x);

  const TensorPtr logits = router->forward(x);
  std::vector<TensorPtr> inputs{logits};
  std::vector<tcapint> used; // the expert for each of the other inputs
  std::vector<real1> out(rows * d, ZERO_R1);
  for (tcapint e = 0U; e < count; ++e) {
    const std::vector<std::pair<tcapint, real1>> &job = jobs[e];
    const tcapint n = job.size();
    if (!n) {
      continue;
    }
    std::vector<real1> in(n * d);
    for (tcapint j = 0U; j < d; ++j) {
      for (tcapint i = 0U; i < n; ++i) {
        in[i + j * n] = xv[job[i].first + j * rows];
      }
    }
    std::vector<tcapint> from(n);
    for (tcapint i = 0U; i < n; ++i) {
      from[i] = job[i].first;
    }
    const TensorPtr y = experts[e]->forward(
        dense_result(in, std::vector<tcapint>{n, d}, {x},
                     [from, rows, n, d](const std::vector<real1> &dy,
                                        const std::vector<real1 *> &dx) {
                       for (tcapint j = 0U; j < d; ++j) {
                         for (tcapint i = 0U; i < n; ++i) {
                           dx[0U][from[i] + j * rows] += dy[i + j * n];
                         }
                       }
                     }));
    const std::vector<real1> yv = to_heap(y);
    for (tcapint j = 0U; j < d; ++j) {
      for (tcapint i = 0U; i < n; ++i) {
        out[job[i].first + j * rows] += job[i].second * yv[i + j * n];
      }
    }
    inputs.push_back(y);
    used.push_back(e);
  }

  const bool is_norm = is_normalized;
  const TensorPtr y = dense_result(
      out, x->shape, inputs,
      [=](const std::vector<real1> &dy, const std::vector<real1 *> &dx) {
        // The gradient of the weight of each expert, for each row
        std::vector<real1> g(rows * count, ZERO_R1);
        std::vector<real1_f> total(rows, ZERO_R1_F);
        for (size_t k = 0U; k < used.size(); ++k) {
          const std::vector<std::pair<tcapint, real1>> &job = jobs[used[k]];
          const tcapint n = job.size();
          const std::vector<real1> yv = to_heap(inputs[k + 1U]);
          real1 *dyk = dx[k + 1U];
          for (tcapint i = 0U; i < n; ++i) {
            const tcapint r = job[i].first;
            const real1 w = job[i].second;
            real1_f sum = ZERO_R1_F;
            for (tcapint j = 0U; j < d; ++j) {
              const real1 v = dy[r + j * rows];
              sum += (real1_f)(v * yv[i + j * n]);
              if (dyk) {
                dyk[i + j * n] += w * v;
              }
            }
            g[r + used[k] * rows] = (real1)sum;
            total[r] += (real1_f)w * sum;
          }
        }
        if (!dx[0U]) {
          return;
        }
        // The weights are a softmax: of all experts, or of the chosen ones.
        if (is_norm) {
          for (const tcapint &e : used) {
            for (const std::pair<tcapint, real1> &job : jobs[e]) {
              const tcapint i = job.first + e * rows;
              dx[0U][i] += job.second * (g[i] - (real1)total[job.first]);
            }
          }
          return;
        }
        const std::vector<real1> z = to_heap(inputs[0U]);
        for (tcapint r = 0U; r < rows; ++r) {
          real1_f top = (real1_f)z[r];
          for (tcapint e = 1U; e < count; ++e) {
            top = std::max(top, (real1_f)z[r + e * rows]);
          }
          real1_f sum = ZERO_R1_F;
          for (tcapint e = 0U; e < count; ++e) {
            sum += std::exp((real1_f)z[r + e * rows] - top);
          }
          for (tcapint e = 0U; e < count; ++e) {
            const tcapint i = r + e * rows;
            dx[0U][i] += (real1)(std::exp((real1_f)z[i] - top) / sum *
                                 ((real1_f)g[i] - total[r]));
          }
        }
      });
  if (!shared_expert) {
    return y;
  }

  return y +
         Tensor::sigmoid(shared_gate->forward(x)) * shared_expert->forward(x);
}

void MixtureOfExperts::save(std::ostream &os) const {
  Module::save(os);
  Serializer::write_tcapint(os, hidden_size);
  Serializer::write_tcapint(os, top_k);
  Serializer::write_bool(os, is_normalized);
  Serializer::write_tcapint(os, (tcapint)experts.size());
  router->save(os);
  for (const SwiGLUPtr &e : experts) {
    e->save(os);
  }
  if (shared_expert) {
    shared_gate->save(os);
    shared_expert->save(os);
  }
}
} // namespace Weed
