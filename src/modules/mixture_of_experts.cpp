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
  for (const SwiGLUPtr &e : experts) {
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
  for (const SwiGLUPtr &e : experts) {
    e->train();
  }
}
void MixtureOfExperts::eval() {
  router->eval();
  for (const SwiGLUPtr &e : experts) {
    e->eval();
  }
}
void MixtureOfExperts::migrate_cpu() {
  router->migrate_cpu();
  for (const SwiGLUPtr &e : experts) {
    e->migrate_cpu();
  }
}
void MixtureOfExperts::migrate_gpu() {
  router->migrate_gpu();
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

// The product with the router, [count, rows], from column-major input
//
// (A BLAS library can wake all of its threads for this. They then keep spinning
// for a while, and get in the way of the threads of the experts.)
static std::vector<real1> route(const Linear &router, const real1 *x,
                                const tcapint &rows, const tcapint &count) {
  constexpr tcapint LANES = 16U;
  const tcapint d = router.in_features;
  const TensorPtr wt = router.weight->cast(DeviceTag::CPU);
  const TensorPtr wc = Tensor::contiguous(wt);
  const real1 *w =
      static_cast<CpuRealStorage *>(wc->storage.get())->data.get() + wc->offset;

  std::vector<real1> out(rows * count);
  std::vector<real1> row(d);
  for (tcapint m = 0U; m < rows; ++m) {
    for (tcapint k = 0U; k < d; ++k) {
      row[k] = x[m + k * rows];
    }
    for (tcapint e = 0U; e < count; ++e) {
      const real1 *we = w + e * d;
      real1 acc[LANES] = {};
      tcapint k = 0U;
      for (; (k + LANES) <= d; k += LANES) {
        for (tcapint l = 0U; l < LANES; ++l) {
          acc[l] += we[k + l] * row[k + l];
        }
      }
      for (; k < d; ++k) {
        acc[0U] += we[k] * row[k];
      }
      for (tcapint l = 0U; l < LANES; ++l) {
        out[e + m * count] += acc[l];
      }
    }
  }

  return out;
}

TensorPtr MixtureOfExperts::forward(const TensorPtr x) {
  if (x->requires_grad || router->weight->requires_grad) {
    throw std::domain_error("MixtureOfExperts is only for inference!");
  }

  const tcapint rows = x->get_broadcast_size() / hidden_size;
  const TensorPtr xc = Tensor::contiguous(x)->cast(DeviceTag::CPU);
  const CpuRealStorage &xs = *static_cast<CpuRealStorage *>(xc->storage.get());

  const tcapint count = experts.size();
  const std::vector<real1> logits =
      route(*router, &(xs.data.get()[xc->offset]), rows, count);

  // For every expert, the rows that it gets, and their weights
  std::vector<std::vector<std::pair<tcapint, real1>>> jobs(count);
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

  return std::make_shared<Tensor>(out, x->shape);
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
}
} // namespace Weed
