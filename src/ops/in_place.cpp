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

#include "ops/in_place.hpp"
#include "common/parallel_for.hpp"
#include "ops/dense.hpp"
#include "ops/util.hpp"
#include "tensors/flat_tensors.hpp"

#if ENABLE_GPU
#include "ops/gpu_flat.hpp"
#endif

#define DEVICE_SWITCH(cpu, gpu, a, b)                                          \
  switch (a.storage->device) {                                                 \
  case DeviceTag::GPU:                                                         \
    gpu(a, b);                                                                 \
    break;                                                                     \
  case DeviceTag::CPU:                                                         \
  default:                                                                     \
    cpu(a, b);                                                                 \
  }

#define ADD_KERNEL()                                                           \
  const auto fn = [&](const tcapint &i, const unsigned &cpu) {                 \
    pa->add(i, (*pb)[i]);                                                      \
  }

#define SUB_KERNEL()                                                           \
  const auto fn = [&](const tcapint &i, const unsigned &cpu) {                 \
    pa->add(i, -(*pb)[i]);                                                     \
  }

#define DISPATCH_GPU_KERNEL(type, type2, api_call)                             \
  GPU_FLAT_IN_PLACE(type, type2, api_call)

namespace Weed {
template <typename T1, typename T2, typename T3>
static void cpu_add(Tensor &a, const Tensor &b) {
  CPU_INIT_2_IN_PLACE(T1, T2);
  ADD_KERNEL();
  SPARSE_CPU_2_SWITCH(T3);
}
// The most common case: a += scale * b, if both are plain arrays
static bool dense_in_place(const real1 &scale, Tensor &a, const Tensor &b) {
  real1 *x = dense_view(a);
  const real1 *y = dense_view(b);
  if (!x || !y) {
    return false;
  }
  dense_parts(a.get_broadcast_size(),
              [&](const size_t &begin, const size_t &end) {
                dense_axpy(scale, y + begin, x + begin, end - begin);
              });

  return true;
}
static inline void cpu_real_add(Tensor &a, const Tensor &b) {
  if (dense_in_place(ONE_R1, a, b)) {
    return;
  }
  cpu_add<RealTensor, RealTensor, SparseCpuRealStorage>(a, b);
}
static inline void cpu_complex_add(Tensor &a, const Tensor &b) {
  cpu_add<ComplexTensor, ComplexTensor, SparseCpuComplexStorage>(a, b);
}
static inline void cpu_mixed_add(Tensor &a, const Tensor &b) {
  cpu_add<ComplexTensor, RealTensor, SparseCpuRealStorage>(a, b);
}
#if ENABLE_GPU
static void gpu_real_add(Tensor &a, const Tensor &b) {
  DISPATCH_GPU_KERNEL(GpuRealStorage, GpuRealStorage,
                      OCL_API_ADD_IN_PLACE_REAL);
}
static void gpu_complex_add(Tensor &a, const Tensor &b) {
  DISPATCH_GPU_KERNEL(GpuComplexStorage, GpuComplexStorage,
                      OCL_API_ADD_IN_PLACE_COMPLEX);
}
static void gpu_mixed_add(Tensor &a, const Tensor &b) {
  DISPATCH_GPU_KERNEL(GpuComplexStorage, GpuRealStorage,
                      OCL_API_ADD_IN_PLACE_MIXED);
}
#endif

template <typename T1, typename T2, typename T3>
static void cpu_sub(Tensor &a, const Tensor &b) {
  CPU_INIT_2_IN_PLACE(T1, T2);
  SUB_KERNEL();
  SPARSE_CPU_2_SWITCH(T3);
}
static inline void cpu_real_sub(Tensor &a, const Tensor &b) {
  if (dense_in_place(-ONE_R1, a, b)) {
    return;
  }
  cpu_sub<RealTensor, RealTensor, SparseCpuRealStorage>(a, b);
}
static inline void cpu_complex_sub(Tensor &a, const Tensor &b) {
  cpu_sub<ComplexTensor, ComplexTensor, SparseCpuComplexStorage>(a, b);
}
static inline void cpu_mixed_sub(Tensor &a, const Tensor &b) {
  cpu_sub<ComplexTensor, RealTensor, SparseCpuRealStorage>(a, b);
}

#if ENABLE_GPU
static void gpu_real_sub(Tensor &a, const Tensor &b) {
  DISPATCH_GPU_KERNEL(GpuRealStorage, GpuRealStorage,
                      OCL_API_SUB_IN_PLACE_REAL);
}
static void gpu_complex_sub(Tensor &a, const Tensor &b) {
  DISPATCH_GPU_KERNEL(GpuComplexStorage, GpuComplexStorage,
                      OCL_API_SUB_IN_PLACE_COMPLEX);
}
static void gpu_mixed_sub(Tensor &a, const Tensor &b) {
  DISPATCH_GPU_KERNEL(GpuComplexStorage, GpuRealStorage,
                      OCL_API_SUB_IN_PLACE_MIXED);
}
#endif

void InPlaceKernel::in_place(Tensor &a, const Tensor &b) {
  validate_all_same_device({&a, &b}, "InPlaceKernel::in_place");
  const tcapint aSize = a.get_broadcast_size();
  const tcapint bSize = b.get_broadcast_size();
  if (aSize != bSize) {
    throw std::invalid_argument("In InPlaceKernel::in_place(a, b, out), 'a' "
                                "size does not match 'b' size!");
  }
  const bool isAComplex = a.storage->dtype == DType::COMPLEX;
  const bool isBComplex = b.storage->dtype == DType::COMPLEX;
  if (isBComplex && !isAComplex) {
    throw std::invalid_argument(
        "Cannot combine complex tensors into real1 tensor!");
  }
  if (isAComplex && isBComplex) {
#if ENABLE_GPU
    DEVICE_SWITCH(cpu_complex, gpu_complex, a, b);
#else
    cpu_complex(a, b);
#endif
  } else if (isAComplex) {
#if ENABLE_GPU
    DEVICE_SWITCH(cpu_mixed, gpu_mixed, a, b);
#else
    cpu_mixed(a, b);
#endif
  } else {
#if ENABLE_GPU
    DEVICE_SWITCH(cpu_real, gpu_real, a, b);
#else
    cpu_real(a, b);
#endif
  }
}

InPlaceKernel add_in_place_kernel = {cpu_real_add,  cpu_complex_add,
                                     cpu_mixed_add,
#if ENABLE_GPU
                                     gpu_real_add,  gpu_complex_add,
                                     gpu_mixed_add
#endif
};
InPlaceKernel sub_in_place_kernel = {cpu_real_sub,  cpu_complex_sub,
                                     cpu_mixed_sub,
#if ENABLE_GPU
                                     gpu_real_sub,  gpu_complex_sub,
                                     gpu_mixed_sub
#endif
};

void add_in_place(Tensor &a, const Tensor &b) {
  add_in_place_kernel.in_place(a, b);
}
void sub_in_place(Tensor &a, const Tensor &b) {
  sub_in_place_kernel.in_place(a, b);
}
} // namespace Weed
