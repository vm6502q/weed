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

#include "ops/dense.hpp"
#include "common/parallel_for.hpp"
#include "common/simd_clones.hpp"
#include "storage/all_storage.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#if WEED_ENABLE_PTHREAD
#include <future>
#endif

namespace Weed {
real1 *dense_view(const Tensor &x) {
  if ((x.storage->device != DeviceTag::CPU) ||
      (x.storage->dtype != DType::REAL) || x.storage->is_sparse()) {
    return nullptr;
  }
  tcapint stride = 1U;
  for (size_t i = 0U; i < x.shape.size(); ++i) {
    if ((x.shape[i] > 1U) && (x.stride[i] != stride)) {
      return nullptr;
    }
    stride *= x.shape[i];
  }

  return static_cast<CpuRealStorage *>(x.storage.get())->data.get() + x.offset;
}

real1 *dense_data(const TensorPtr &x) {
  return x->requires_grad ? nullptr : dense_view(*x);
}

std::vector<real1> to_heap(const TensorPtr &x) {
  const size_t n = x->get_broadcast_size();
  if (const real1 *d = dense_view(*x)) {
    return std::vector<real1>(d, d + n);
  }

  // (This also covers broadcast tensors, which store less than n elements.)
  const TensorPtr xc = x->cast(DeviceTag::CPU);
  const RealStorage &s = *static_cast<RealStorage *>(xc->storage.get());
  std::vector<real1> v(n);
  for (size_t i = 0U; i < n; ++i) {
    v[i] = s[xc->get_storage_index(i)];
  }

  return v;
}

TensorPtr dense_add(const TensorPtr &x, const TensorPtr &y) {
  const real1 *a = dense_data(x);
  const real1 *b = dense_data(y);
  if (!a || !b || (x->shape != y->shape)) {
    return x + y;
  }
  std::vector<real1> out(x->get_broadcast_size());
  for (size_t i = 0U; i < out.size(); ++i) {
    out[i] = a[i] + b[i];
  }

  return std::make_shared<Tensor>(out, x->shape, false, DeviceTag::CPU);
}

void dense_rms_norm(const real1 *data, const real1 *weight, const tcapint &rows,
                    const tcapint &d, const real1_f &eps, real1 *out) {
  std::vector<real1> scale(rows, ZERO_R1);
  if (rows == 1U) {
    scale[0U] = dense_dot(data, data, d);
  } else {
    for (tcapint j = 0U; j < d; ++j) {
      const real1 *x = data + j * rows;
      for (tcapint r = 0U; r < rows; ++r) {
        scale[r] += x[r] * x[r];
      }
    }
  }
  for (real1 &s : scale) {
    s = (real1)(ONE_R1_F / std::sqrt((real1_f)s / (real1_f)d + eps));
  }
  for (tcapint j = 0U; j < d; ++j) {
    for (tcapint r = 0U; r < rows; ++r) {
      out[r + j * rows] = data[r + j * rows] * scale[r] * weight[j];
    }
  }
}

#if WEED_FPPOW == 5
// 1 + exp(-x), to float precision. (Unlike a call of std::exp(), the compiler
// can vectorize this. The polynomial is from the Cephes library.)
static inline real1 one_plus_exp_neg(const real1 &x_) {
  const real1 x = -std::max((real1)-87.0f, std::min((real1)87.0f, x_));
  const int32_t n = (int32_t)(x * 1.44269504f + ((x < ZERO_R1) ? -0.5f : 0.5f));
  const real1 f = (real1)n;
  const real1 r = (x - f * 0.693359375f) + f * 2.12194440e-4f;
  real1 p = 1.9875691500e-4f;
  p = p * r + 1.3981999507e-3f;
  p = p * r + 8.3334519073e-3f;
  p = p * r + 4.1665795894e-2f;
  p = p * r + 1.6666665459e-1f;
  p = p * r + 5.0000001201e-1f;
  p = p * r * r + r + ONE_R1;
  const int32_t bits = (n + 127) << 23;
  real1 power;
  std::memcpy(&power, &bits, sizeof(power));

  return ONE_R1 + p * power;
}
#else
static inline real1 one_plus_exp_neg(const real1 &x) {
  return ONE_R1 + (real1)std::exp(-x);
}
#endif

WEED_SIMD_CLONES
void dense_gate(real1 *x, const real1 *gate, const size_t &n) {
  for (size_t i = 0U; i < n; ++i) {
    x[i] /= one_plus_exp_neg(gate[i]);
  }
}

WEED_SIMD_CLONES
void dense_sigmoid(real1 *x, const size_t &n) {
  for (size_t i = 0U; i < n; ++i) {
    x[i] = ONE_R1 / one_plus_exp_neg(x[i]);
  }
}

void dense_jobs(const tcapint &jobs, const tcapint &work,
                const std::function<void(const tcapint &)> &fn) {
  const auto run = [&fn](const tcapint begin, const tcapint end) {
    for (tcapint i = begin; i < end; ++i) {
      fn(i);
    }
  };
#if WEED_ENABLE_PTHREAD
  const tcapint MIN_WORK = 1U << 18U;
  const tcapint threads = std::min(
      std::min((tcapint)pfControl.GetNumCores(), jobs), work / MIN_WORK);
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
}

void dense_parts(
    const size_t &n,
    const std::function<void(const size_t &, const size_t &)> &fn) {
  const size_t PART = 1U << 16U;
  dense_jobs((n + PART - 1U) / PART, n, [&](const tcapint &i) {
    fn(i * PART, std::min(n, (size_t)(i + 1U) * PART));
  });
}

WEED_SIMD_CLONES
real1 dense_dot(const real1 *x, const real1 *y, const size_t &n) {
  // (Separate sums let the compiler vectorize this, in strict arithmetic.)
  constexpr size_t LANES = 16U;
  real1 acc[LANES] = {};
  size_t i = 0U;
  for (; (i + LANES) <= n; i += LANES) {
    for (size_t k = 0U; k < LANES; ++k) {
      acc[k] += x[i + k] * y[i + k];
    }
  }
  real1 sum = ZERO_R1;
  for (; i < n; ++i) {
    sum += x[i] * y[i];
  }
  for (size_t k = 0U; k < LANES; ++k) {
    sum += acc[k];
  }

  return sum;
}

WEED_SIMD_CLONES
void dense_axpy(const real1 &a, const real1 *x, real1 *y, const size_t &n) {
  const real1 c = a;
  for (size_t i = 0U; i < n; ++i) {
    y[i] += c * x[i];
  }
}
} // namespace Weed
