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
#include "common/simd_clones.hpp"
#include "storage/all_storage.hpp"

#include <cmath>

namespace Weed {
real1 *dense_data(const TensorPtr &x) {
  if (x->requires_grad || (x->storage->device != DeviceTag::CPU) ||
      (x->storage->dtype != DType::REAL) || x->storage->is_sparse()) {
    return nullptr;
  }
  tcapint stride = 1U;
  for (size_t i = 0U; i < x->shape.size(); ++i) {
    if ((x->shape[i] > 1U) && (x->stride[i] != stride)) {
      return nullptr;
    }
    stride *= x->shape[i];
  }

  return static_cast<CpuRealStorage *>(x->storage.get())->data.get() +
         x->offset;
}

std::vector<real1> to_heap(const TensorPtr &x) {
  const size_t n = x->get_broadcast_size();
  if (const real1 *d = dense_data(x)) {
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

void dense_gate(real1 *x, const real1 *gate, const size_t &n) {
  for (size_t i = 0U; i < n; ++i) {
    x[i] /= ONE_R1 + (real1)std::exp(-gate[i]);
  }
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
