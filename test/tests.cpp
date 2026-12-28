//////////////////////////////////////////////////////////////////////////////////////
//
// (C) Daniel Strano and the Qrack contributors 2017-2021. All rights reserved.
//
// This is a multithreaded, universal quantum register simulation, allowing
// (nonphysical) register cloning and direct measurement of probability and
// phase, to leverage what advantages classical emulation of qubits can have.
//
// Licensed under the GNU Lesser General Public License V3.
// See LICENSE.md in the project root or
// https://www.gnu.org/licenses/lgpl-3.en.html for details.

#include <cstdio>
#include <fstream>
#include <iostream>
#include <random>
#include <sstream>

#include "catch.hpp"

#include "tests.hpp"

#include "autograd/adam.hpp"
#include "autograd/cross_entropy_loss.hpp"
#include "autograd/sgd.hpp"
#include "autograd/zero_grad.hpp"
#include "modules/embedding.hpp"
#include "modules/gated_delta_net.hpp"
#include "modules/gru.hpp"
#include "modules/hyper_decoder_layer.hpp"
#include "modules/learned_positional_encoding.hpp"
#include "modules/linear.hpp"
#include "modules/lstm.hpp"
#include "modules/mixture_of_experts.hpp"
#include "modules/positional_encoding.hpp"
#include "modules/quantized_linear.hpp"
#include "modules/qwen_decoder_layer.hpp"
#include "modules/sequential.hpp"
#include "modules/transformer_encoder_layer.hpp"
#include "ops/dense.hpp"
#include "ops/triu_fill.hpp"
#include "storage/all_storage.hpp"
#include "tensors/complex_scalar.hpp"
#include "tensors/real_scalar.hpp"
#include "tensors/real_tensor.hpp"
#include "tensors/symbol_tensor.hpp"

using namespace Weed;

#define R(v) real1(v)
#define C(v) complex(R(v))

#define EPSILON 0.01f
#define REQUIRE_FLOAT(A, B)                                                    \
  do {                                                                         \
    real1_f __tmp_a = A;                                                       \
    real1_f __tmp_b = B;                                                       \
    REQUIRE(__tmp_a < (__tmp_b + EPSILON));                                    \
    REQUIRE(__tmp_a > (__tmp_b - EPSILON));                                    \
  } while (0);
#define REQUIRE_CMPLX(A, B) REQUIRE(std::norm((A) - (B)) < EPSILON);

#define GET_REAL(ptr) static_cast<RealScalar *>((ptr).get())->get_item()
#define GET_COMPLEX(ptr) static_cast<ComplexScalar *>((ptr).get())->get_item()

TEST_CASE("test_fill_value_real") {
  TensorPtr x = std::make_shared<RealScalar>(R(1), true, DeviceTag::CPU);
  static_cast<CpuRealStorage *>(x->storage.get())->FillValue(R(2));
  REQUIRE(GET_REAL(x) == R(2));

  x = std::make_shared<ComplexScalar>(C(1), true, DeviceTag::CPU);
  static_cast<CpuComplexStorage *>(x->storage.get())->FillValue(R(2));
  REQUIRE_CMPLX(GET_COMPLEX(x), R(2));

#if ENABLE_GPU
  x = std::make_shared<RealScalar>(R(1), true, DeviceTag::GPU);
  static_cast<GpuRealStorage *>(x->storage.get())->FillValue(R(2));
  REQUIRE(GET_REAL(x) == R(2));

  x = std::make_shared<ComplexScalar>(C(1), true, DeviceTag::GPU);
  static_cast<GpuComplexStorage *>(x->storage.get())->FillValue(R(2));
  REQUIRE_CMPLX(GET_COMPLEX(x), R(2));
#endif
}

#if ENABLE_GPU
TEST_CASE("test_real_cpu_gpu_conversions") {
  TensorPtr x = std::make_shared<RealScalar>(R(2), false, DeviceTag::CPU);
  x->storage = x->storage->gpu();

  REQUIRE(GET_REAL(x) == R(2));

  x = std::make_shared<RealScalar>(R(2), false, DeviceTag::GPU);
  x->storage = x->storage->cpu();

  REQUIRE(GET_REAL(x) == R(2));
}

TEST_CASE("test_complex_cpu_gpu_conversions") {
  TensorPtr x = std::make_shared<ComplexScalar>(C(2), false, DeviceTag::CPU);
  x->storage = x->storage->gpu();

  REQUIRE_CMPLX(GET_COMPLEX(x), R(2));

  x = std::make_shared<ComplexScalar>(C(2), false, DeviceTag::GPU);
  x->storage = x->storage->cpu();

  REQUIRE_CMPLX(GET_COMPLEX(x), R(2));
}
#endif

TEST_CASE("test_sum_real") {
  TensorPtr x =
      std::make_shared<Tensor>(std::vector<real1>{R(1), R(2), R(3)},
                               std::vector<tcapint>{3}, true, TEST_DTAG);
  TensorPtr y = Tensor::sum(x);
  Tensor::backward(y);

  REQUIRE(GET_REAL(y) == R(6));
  REQUIRE(GET_REAL(x->grad) == R(1));
}

TEST_CASE("test_sum_complex") {
  TensorPtr x =
      std::make_shared<Tensor>(std::vector<complex>{R(1), R(2), R(3)},
                               std::vector<tcapint>{3}, true, TEST_DTAG);
  TensorPtr y = Tensor::sum(x);
  Tensor::backward(y);

  REQUIRE_CMPLX(GET_COMPLEX(y), R(6));
  REQUIRE_CMPLX(GET_COMPLEX(x->grad), R(1));
}

TEST_CASE("test_mean_real") {
  TensorPtr x =
      std::make_shared<Tensor>(std::vector<real1>{R(1), R(2), R(3)},
                               std::vector<tcapint>{3}, true, TEST_DTAG);
  TensorPtr y = Tensor::mean(x);
  Tensor::backward(y);

  REQUIRE(GET_REAL(y) == R(2));
  REQUIRE(GET_REAL(x->grad) == R(R(1) / R(3)));
}

TEST_CASE("test_mean_complex") {
  TensorPtr x =
      std::make_shared<Tensor>(std::vector<complex>{R(1), R(2), R(3)},
                               std::vector<tcapint>{3}, true, TEST_DTAG);
  TensorPtr y = Tensor::mean(x);
  Tensor::backward(y);

  REQUIRE_CMPLX(GET_COMPLEX(y), R(2));
  REQUIRE_CMPLX(GET_COMPLEX(x->grad), R(R(1) / R(3)));
}

TEST_CASE("test_variance_real") {
  TensorPtr x =
      std::make_shared<Tensor>(std::vector<real1>{R(1), R(1), R(2)},
                               std::vector<tcapint>{3}, true, TEST_DTAG);
  TensorPtr y = Tensor::variance(x);
  Tensor::backward(y);

  REQUIRE_FLOAT(GET_REAL(y), R(0.03704));
  REQUIRE_FLOAT(GET_REAL(x->grad), R(R(-2) / R(9)));
}

TEST_CASE("test_variance_complex") {
  TensorPtr x =
      std::make_shared<Tensor>(std::vector<complex>{R(1), R(1), R(2)},
                               std::vector<tcapint>{3}, true, TEST_DTAG);
  TensorPtr y = Tensor::variance(x);
  Tensor::backward(y);

  REQUIRE_CMPLX(GET_COMPLEX(y), R(0.03704));
  REQUIRE_CMPLX(GET_COMPLEX(x->grad), R(R(-2) / R(9)));
}

TEST_CASE("test_stddev_real") {
  TensorPtr x =
      std::make_shared<Tensor>(std::vector<real1>{R(1), R(1), R(2)},
                               std::vector<tcapint>{3}, true, TEST_DTAG);
  TensorPtr y = Tensor::stddev(x);
  Tensor::backward(y);

  REQUIRE_FLOAT(GET_REAL(y), R(sqrt(0.03704)));
  REQUIRE_FLOAT(GET_REAL(x->grad), R(-0.3849));
}

TEST_CASE("test_stddev_complex") {
  TensorPtr x =
      std::make_shared<Tensor>(std::vector<complex>{R(1), R(1), R(2)},
                               std::vector<tcapint>{3}, true, TEST_DTAG);
  TensorPtr y = Tensor::stddev(x);
  Tensor::backward(y);

  REQUIRE_CMPLX(GET_COMPLEX(y), R(sqrt(0.03704)));
  REQUIRE_CMPLX(GET_COMPLEX(x->grad), R(-0.3849));
}

TEST_CASE("test_sum_axis_real") {
  TensorPtr x = std::make_shared<Tensor>(
      std::vector<real1>{R(1), R(1)}, std::vector<tcapint>{2}, true, TEST_DTAG);
  TensorPtr y = Tensor::sum(x, 0U);
  Tensor::backward(y);

  REQUIRE(GET_REAL(y) == R(2));

  RealStorage *xg = static_cast<RealStorage *>(x->grad->storage.get());
  REQUIRE((*xg)[0] == R(1));
  REQUIRE((*xg)[1] == R(1));
}

TEST_CASE("test_sum_axis_complex") {
  TensorPtr x =
      std::make_shared<Tensor>(std::vector<complex>{R(1), R(1)},
                               std::vector<tcapint>{2}, true, TEST_DTAG);
  TensorPtr y = Tensor::sum(x, 0U);
  Tensor::backward(y);

  REQUIRE_CMPLX(GET_COMPLEX(y), R(2));

  ComplexStorage *xg = static_cast<ComplexStorage *>(x->grad->storage.get());
  REQUIRE((*xg)[0] == R(1));
  REQUIRE((*xg)[1] == R(1));
}

TEST_CASE("test_max_axis") {
  TensorPtr x = std::make_shared<Tensor>(
      std::vector<real1>{R(0), R(1)}, std::vector<tcapint>{2}, true, TEST_DTAG);
  TensorPtr y = Tensor::max(x, 0U);
  Tensor::backward(y);

  REQUIRE(GET_REAL(y) == R(1));

  RealStorage *xg = static_cast<RealStorage *>(x->grad->storage.get());
  REQUIRE((*xg)[0] == R(0));
  REQUIRE((*xg)[1] == R(1));
}

TEST_CASE("test_min_axis") {
  TensorPtr x = std::make_shared<Tensor>(
      std::vector<real1>{R(0), R(1)}, std::vector<tcapint>{2}, true, TEST_DTAG);
  TensorPtr y = Tensor::min(x, 0U);
  Tensor::backward(y);

  REQUIRE(GET_REAL(y) == R(0));

  RealStorage *xg = static_cast<RealStorage *>(x->grad->storage.get());
  REQUIRE((*xg)[0] == R(1));
  REQUIRE((*xg)[1] == R(0));
}

TEST_CASE("test_scalar_relu") {
  TensorPtr x = std::make_shared<RealScalar>(R(2), true, TEST_DTAG);
  TensorPtr y = Tensor::relu(x);
  Tensor::backward(y);

  REQUIRE(GET_REAL(y) == R(2));
  REQUIRE(GET_REAL(x->grad) == R(1));

  x = std::make_shared<RealScalar>(R(-2), true, TEST_DTAG);
  y = Tensor::relu(x);
  Tensor::backward(y);

  REQUIRE(GET_REAL(y) == ZERO_CMPLX);
  REQUIRE(GET_REAL(x->grad) == ZERO_CMPLX);
}

TEST_CASE("test_scalar_relu_complex_grad") {
  TensorPtr x = std::make_shared<RealScalar>(R(2), true, TEST_DTAG);
  TensorPtr y = Tensor::relu(x);
  TensorPtr z = std::make_shared<ComplexScalar>(R(2), true, TEST_DTAG);
  TensorPtr w = y * z;
  Tensor::backward(w);

  REQUIRE(GET_REAL(y) == R(2));
  REQUIRE_CMPLX(GET_COMPLEX(x->grad), R(2));

  x = std::make_shared<RealScalar>(R(-2), true, TEST_DTAG);
  y = Tensor::relu(x);
  z = std::make_shared<ComplexScalar>(R(2), true, TEST_DTAG);
  w = y * z;
  Tensor::backward(w);

  REQUIRE(GET_REAL(y) == ZERO_CMPLX);
  REQUIRE_CMPLX(GET_COMPLEX(x->grad), ZERO_CMPLX);
}

TEST_CASE("test_scalar_relu_mixed_grad") {
  TensorPtr x = std::make_shared<RealScalar>(R(2), true, TEST_DTAG);
  TensorPtr y = Tensor::relu(x);
  x->grad->upcast(DType::COMPLEX);
  Tensor::backward(y);

  REQUIRE(GET_REAL(y) == R(2));
  REQUIRE_CMPLX(GET_COMPLEX(x->grad), R(1));

  x = std::make_shared<RealScalar>(R(-2), true, TEST_DTAG);
  y = Tensor::relu(x);
  x->grad->upcast(DType::COMPLEX);
  Tensor::backward(y);

  REQUIRE(GET_REAL(y) == ZERO_CMPLX);
  REQUIRE_CMPLX(GET_COMPLEX(x->grad), ZERO_CMPLX);
}

TEST_CASE("test_scalar_sigmoid") {
  TensorPtr x = std::make_shared<RealScalar>(R(0), true, TEST_DTAG);
  TensorPtr y = Tensor::sigmoid(x);
  Tensor::backward(y);

  REQUIRE(GET_REAL(y) == R(0.5));
  REQUIRE(GET_REAL(x->grad) == R(0.25));
}

TEST_CASE("test_scalar_sigmoid_complex_grad") {
  TensorPtr x = std::make_shared<RealScalar>(R(0), true, TEST_DTAG);
  TensorPtr y = Tensor::sigmoid(x);
  TensorPtr z = std::make_shared<ComplexScalar>(R(1), true, TEST_DTAG);
  TensorPtr w = y * z;
  Tensor::backward(w);

  REQUIRE(GET_REAL(y) == R(0.5));
  REQUIRE_CMPLX(GET_COMPLEX(x->grad), R(0.25));
}

TEST_CASE("test_scalar_sigmoid_mixed_grad") {
  TensorPtr x = std::make_shared<RealScalar>(R(0), true, TEST_DTAG);
  TensorPtr y = Tensor::sigmoid(x);
  x->grad->upcast(DType::COMPLEX);
  Tensor::backward(y);

  REQUIRE(GET_REAL(y) == R(0.5));
  REQUIRE_CMPLX(GET_COMPLEX(x->grad), R(0.25));
}

TEST_CASE("test_scalar_tanh") {
  TensorPtr x = std::make_shared<RealScalar>(R(0), true, TEST_DTAG);
  TensorPtr y = Tensor::tanh(x);
  Tensor::backward(y);

  REQUIRE(GET_REAL(y) == R(0));
  REQUIRE(GET_REAL(x->grad) == R(1.0));
}

TEST_CASE("test_scalar_tanh_complex_grad") {
  TensorPtr x = std::make_shared<RealScalar>(R(0), true, TEST_DTAG);
  TensorPtr y = Tensor::tanh(x);
  TensorPtr z = std::make_shared<ComplexScalar>(R(1), true, TEST_DTAG);
  TensorPtr w = y * z;
  Tensor::backward(w);

  REQUIRE(GET_REAL(y) == R(0));
  REQUIRE_CMPLX(GET_COMPLEX(x->grad), R(1.0));
}

TEST_CASE("test_scalar_tanh_mixed_grad") {
  TensorPtr x = std::make_shared<RealScalar>(R(0), true, TEST_DTAG);
  TensorPtr y = Tensor::tanh(x);
  x->grad->upcast(DType::COMPLEX);
  Tensor::backward(y);

  REQUIRE(GET_REAL(y) == R(0));
  REQUIRE_CMPLX(GET_COMPLEX(x->grad), R(1.0));
}

TEST_CASE("test_scalar_sin") {
  TensorPtr x = std::make_shared<RealScalar>(R(0), true, TEST_DTAG);
  TensorPtr y = Tensor::sin(x);
  Tensor::backward(y);

  REQUIRE(GET_REAL(y) == R(0));
  REQUIRE(GET_REAL(x->grad) == R(1.0));
}

TEST_CASE("test_scalar_sin_complex_grad") {
  TensorPtr x = std::make_shared<RealScalar>(R(0), true, TEST_DTAG);
  TensorPtr y = Tensor::sin(x);
  TensorPtr z = std::make_shared<ComplexScalar>(R(1), true, TEST_DTAG);
  TensorPtr w = y * z;
  Tensor::backward(w);

  REQUIRE(GET_REAL(y) == R(0));
  REQUIRE_CMPLX(GET_COMPLEX(x->grad), R(1.0));
}

TEST_CASE("test_scalar_sin_mixed_grad") {
  TensorPtr x = std::make_shared<RealScalar>(R(0), true, TEST_DTAG);
  TensorPtr y = Tensor::sin(x);
  x->grad->upcast(DType::COMPLEX);
  Tensor::backward(y);

  REQUIRE(GET_REAL(y) == R(0));
  REQUIRE_CMPLX(GET_COMPLEX(x->grad), R(1.0));
}

TEST_CASE("test_scalar_cos") {
  TensorPtr x = std::make_shared<RealScalar>(R(0), true, TEST_DTAG);
  TensorPtr y = Tensor::cos(x);
  Tensor::backward(y);

  REQUIRE(GET_REAL(y) == R(1.0));
  REQUIRE(GET_REAL(x->grad) == R(0));
}

TEST_CASE("test_scalar_cos_complex_grad") {
  TensorPtr x = std::make_shared<RealScalar>(R(0), true, TEST_DTAG);
  TensorPtr y = Tensor::cos(x);
  TensorPtr z = std::make_shared<ComplexScalar>(R(1), true, TEST_DTAG);
  TensorPtr w = y * z;
  Tensor::backward(w);

  REQUIRE(GET_REAL(y) == R(1.0));
  REQUIRE_CMPLX(GET_COMPLEX(x->grad), R(0));
}

TEST_CASE("test_scalar_cos_mixed_grad") {
  TensorPtr x = std::make_shared<RealScalar>(R(0), true, TEST_DTAG);
  TensorPtr y = Tensor::cos(x);
  x->grad->upcast(DType::COMPLEX);
  Tensor::backward(y);

  REQUIRE(GET_REAL(y) == R(1.0));
  REQUIRE_CMPLX(GET_COMPLEX(x->grad), R(0));
}

TEST_CASE("test_max") {
  TensorPtr x =
      std::make_shared<Tensor>(std::vector<real1>{R(1), R(2), R(3)},
                               std::vector<tcapint>{3}, true, TEST_DTAG);
  TensorPtr y = Tensor::max(x);
  Tensor::backward(y);

  REQUIRE(GET_REAL(y) == R(3));

  RealStorage *xg = static_cast<RealStorage *>(x->grad->storage.get());
  REQUIRE((*xg)[0] == R(0));
  REQUIRE((*xg)[1] == R(0));
  REQUIRE((*xg)[2] == R(1));
}

TEST_CASE("test_max_complex_grad") {
  TensorPtr x =
      std::make_shared<Tensor>(std::vector<real1>{R(1), R(2), R(3)},
                               std::vector<tcapint>{3}, true, TEST_DTAG);
  TensorPtr y = Tensor::max(x);
  TensorPtr z = std::make_shared<ComplexScalar>(R(1), true, TEST_DTAG);
  TensorPtr w = y * z;
  Tensor::backward(w);

  REQUIRE(GET_REAL(y) == R(3));

  ComplexStorage *xg = static_cast<ComplexStorage *>(x->grad->storage.get());
  REQUIRE_CMPLX((*xg)[0], R(0));
  REQUIRE_CMPLX((*xg)[1], R(0));
  REQUIRE_CMPLX((*xg)[2], R(1));
}

TEST_CASE("test_max_mixed_grad") {
  TensorPtr x =
      std::make_shared<Tensor>(std::vector<real1>{R(1), R(2), R(3)},
                               std::vector<tcapint>{3}, true, TEST_DTAG);
  TensorPtr y = Tensor::max(x);
  x->grad->upcast(DType::COMPLEX);
  Tensor::backward(y);

  REQUIRE(GET_REAL(y) == R(3));

  ComplexStorage *xg = static_cast<ComplexStorage *>(x->grad->storage.get());
  REQUIRE_CMPLX((*xg)[0], R(0));
  REQUIRE_CMPLX((*xg)[1], R(0));
  REQUIRE_CMPLX((*xg)[2], R(1));
}

TEST_CASE("test_min") {
  TensorPtr x =
      std::make_shared<Tensor>(std::vector<real1>{R(1), R(2), R(3)},
                               std::vector<tcapint>{3}, true, TEST_DTAG);
  TensorPtr y = Tensor::min(x);
  Tensor::backward(y);

  REQUIRE(GET_REAL(y) == R(1));

  RealStorage *xg = static_cast<RealStorage *>(x->grad->storage.get());
  REQUIRE((*xg)[0] == R(1));
  REQUIRE((*xg)[1] == R(0));
  REQUIRE((*xg)[2] == R(0));
}

TEST_CASE("test_min_complex_grad") {
  TensorPtr x =
      std::make_shared<Tensor>(std::vector<real1>{R(1), R(2), R(3)},
                               std::vector<tcapint>{3}, true, TEST_DTAG);
  TensorPtr y = Tensor::min(x);
  TensorPtr z = std::make_shared<ComplexScalar>(R(1), true, TEST_DTAG);
  TensorPtr w = y * z;
  Tensor::backward(w);

  REQUIRE(GET_REAL(y) == R(1));

  ComplexStorage *xg = static_cast<ComplexStorage *>(x->grad->storage.get());
  REQUIRE_CMPLX((*xg)[0], R(1));
  REQUIRE_CMPLX((*xg)[1], R(0));
  REQUIRE_CMPLX((*xg)[2], R(0));
}

TEST_CASE("test_min_mixed_grad") {
  TensorPtr x =
      std::make_shared<Tensor>(std::vector<real1>{R(1), R(2), R(3)},
                               std::vector<tcapint>{3}, true, TEST_DTAG);
  TensorPtr y = Tensor::min(x);
  x->grad->upcast(DType::COMPLEX);
  Tensor::backward(y);

  REQUIRE(GET_REAL(y) == R(1));

  ComplexStorage *xg = static_cast<ComplexStorage *>(x->grad->storage.get());
  REQUIRE_CMPLX((*xg)[0], R(1));
  REQUIRE_CMPLX((*xg)[1], R(0));
  REQUIRE_CMPLX((*xg)[2], R(0));
}

TEST_CASE("test_scalar_clamp") {
  TensorPtr x = std::make_shared<RealScalar>(R(2), true, TEST_DTAG);
  TensorPtr y = Tensor::clamp(x, R(1), R(3));
  Tensor::backward(y);

  REQUIRE(GET_REAL(y) == R(2));
  REQUIRE(GET_REAL(x->grad) == R(1));

  x = std::make_shared<RealScalar>(ZERO_R1, true, TEST_DTAG);
  y = Tensor::clamp(x, R(1), R(3));
  Tensor::backward(y);

  REQUIRE(GET_REAL(y) == R(1));
  REQUIRE(GET_REAL(x->grad) == ZERO_R1);

  x = std::make_shared<RealScalar>(R(4), true, TEST_DTAG);
  y = Tensor::clamp(x, R(1), R(3));
  Tensor::backward(y);

  REQUIRE(GET_REAL(y) == R(3));
  REQUIRE(GET_REAL(x->grad) == ZERO_R1);
}

TEST_CASE("test_scalar_clamp_complex_grad") {
  TensorPtr x = std::make_shared<RealScalar>(R(2), true, TEST_DTAG);
  TensorPtr y = Tensor::clamp(x, R(1), R(3));
  TensorPtr z = std::make_shared<ComplexScalar>(R(2), true, TEST_DTAG);
  TensorPtr w = y * z;
  Tensor::backward(w);

  REQUIRE(GET_REAL(y) == R(2));
  REQUIRE_CMPLX(GET_COMPLEX(x->grad), R(2));

  x = std::make_shared<RealScalar>(ZERO_R1, true, TEST_DTAG);
  y = Tensor::clamp(x, R(1), R(3));
  z = std::make_shared<ComplexScalar>(R(2), true, TEST_DTAG);
  w = y * z;
  Tensor::backward(w);

  REQUIRE(GET_REAL(y) == R(1));
  REQUIRE_CMPLX(GET_COMPLEX(x->grad), ZERO_R1);

  x = std::make_shared<RealScalar>(R(4), true, TEST_DTAG);
  y = Tensor::clamp(x, R(1), R(3));
  z = std::make_shared<ComplexScalar>(R(2), true, TEST_DTAG);
  w = y * z;
  Tensor::backward(w);

  REQUIRE(GET_REAL(y) == R(3));
  REQUIRE_CMPLX(GET_COMPLEX(x->grad), ZERO_R1);
}

TEST_CASE("test_scalar_clamp_mixed_grad") {
  TensorPtr x = std::make_shared<RealScalar>(R(2), true, TEST_DTAG);
  TensorPtr y = Tensor::clamp(x, R(1), R(3));
  x->grad->upcast(DType::COMPLEX);
  Tensor::backward(y);

  REQUIRE(GET_REAL(y) == R(2));
  REQUIRE_CMPLX(GET_COMPLEX(x->grad), R(1));

  x = std::make_shared<RealScalar>(ZERO_R1, true, TEST_DTAG);
  y = Tensor::clamp(x, R(1), R(3));
  x->grad->upcast(DType::COMPLEX);
  Tensor::backward(y);

  REQUIRE(GET_REAL(y) == R(1));
  REQUIRE_CMPLX(GET_COMPLEX(x->grad), ZERO_R1);

  x = std::make_shared<RealScalar>(R(4), true, TEST_DTAG);
  y = Tensor::clamp(x, R(1), R(3));
  x->grad->upcast(DType::COMPLEX);
  Tensor::backward(y);

  REQUIRE(GET_REAL(y) == R(3));
  REQUIRE_CMPLX(GET_COMPLEX(x->grad), ZERO_R1);
}

TEST_CASE("test_real_scalar_abs") {
  TensorPtr x = std::make_shared<RealScalar>(R(2), true, TEST_DTAG);
  TensorPtr y = Tensor::abs(x);
  Tensor::backward(y);

  REQUIRE(GET_REAL(y) == R(2));
  REQUIRE(GET_REAL(x->grad) == R(1));

  x = std::make_shared<RealScalar>(R(-2), true, TEST_DTAG);
  y = Tensor::abs(x);
  Tensor::backward(y);

  REQUIRE(GET_REAL(y) == R(2));
  REQUIRE(GET_REAL(x->grad) == R(-1));

  x = std::make_shared<RealScalar>(R(-2), true, TEST_DTAG);
  y = Tensor::abs(x);
  TensorPtr z = std::make_shared<ComplexScalar>(C(2), true, TEST_DTAG);
  TensorPtr w = y + z;
  Tensor::backward(w);

  REQUIRE_CMPLX(GET_COMPLEX(w), C(4));
  REQUIRE(GET_REAL(x->grad) == R(-1));
}

TEST_CASE("test_real_scalar_abs_grad_complex") {
  TensorPtr x = std::make_shared<RealScalar>(R(2), true, TEST_DTAG);
  TensorPtr y = Tensor::abs(x);
  TensorPtr z = std::make_shared<ComplexScalar>(R(2), true, TEST_DTAG);
  TensorPtr w = y * z;
  Tensor::backward(w);

  REQUIRE(GET_REAL(y) == R(2));
  REQUIRE_CMPLX(GET_COMPLEX(x->grad), R(2));

  x = std::make_shared<RealScalar>(R(-2), true, TEST_DTAG);
  y = Tensor::abs(x);
  z = std::make_shared<ComplexScalar>(R(2), true, TEST_DTAG);
  w = y * z;
  Tensor::backward(w);

  REQUIRE(GET_REAL(y) == R(2));
  REQUIRE_CMPLX(GET_COMPLEX(x->grad), R(-2));
}

TEST_CASE("test_complex_scalar_abs") {
  TensorPtr x = std::make_shared<ComplexScalar>(complex(R(2)), true, TEST_DTAG);
  TensorPtr y = Tensor::abs(x);
  Tensor::backward(y);

  REQUIRE(GET_REAL(y) == R(2));
  REQUIRE_CMPLX(GET_COMPLEX(x->grad), R(1));

  x = std::make_shared<ComplexScalar>(complex(R(-2)), true, TEST_DTAG);
  y = Tensor::abs(x);
  Tensor::backward(y);

  REQUIRE(GET_REAL(y) == R(2));
  REQUIRE_CMPLX(GET_COMPLEX(x->grad), R(-1));
}

TEST_CASE("test_complex_scalar_abs_grad_complex") {
  TensorPtr x = std::make_shared<ComplexScalar>(R(2), true, TEST_DTAG);
  TensorPtr y = Tensor::abs(x);
  TensorPtr z = std::make_shared<ComplexScalar>(R(2), true, TEST_DTAG);
  TensorPtr w = y * z;
  Tensor::backward(w);

  REQUIRE(GET_REAL(y) == R(2));
  REQUIRE_CMPLX(GET_COMPLEX(x->grad), R(2));

  x = std::make_shared<ComplexScalar>(R(-2), true, TEST_DTAG);
  y = Tensor::abs(x);
  z = std::make_shared<ComplexScalar>(R(2), true, TEST_DTAG);
  w = y * z;
  Tensor::backward(w);

  REQUIRE(GET_REAL(y) == R(2));
  REQUIRE_CMPLX(GET_COMPLEX(x->grad), R(-2));
}

TEST_CASE("test_real_scalar_abs_mixed_grad") {
  TensorPtr x = std::make_shared<RealScalar>(R(2), true, TEST_DTAG);
  TensorPtr y = Tensor::abs(x);
  x->grad->upcast(DType::COMPLEX);
  Tensor::backward(y);

  REQUIRE(GET_REAL(y) == R(2));
  REQUIRE_CMPLX(GET_COMPLEX(x->grad), R(1));

  x = std::make_shared<RealScalar>(R(-2), true, TEST_DTAG);
  y = Tensor::abs(x);
  x->grad->upcast(DType::COMPLEX);
  Tensor::backward(y);

  REQUIRE(GET_REAL(y) == R(2));
  REQUIRE_CMPLX(GET_COMPLEX(x->grad), R(-1));
}

TEST_CASE("test_real_scalar_pow") {
  TensorPtr x = std::make_shared<RealScalar>(R(2), true, TEST_DTAG);
  TensorPtr y = x ^ R(3);
  Tensor::backward(y);

  REQUIRE(GET_REAL(y) == R(8));
  REQUIRE(GET_REAL(x->grad) == R(12));
}

TEST_CASE("test_complex_scalar_pow") {
  TensorPtr x = std::make_shared<ComplexScalar>(complex(R(2)), true, TEST_DTAG);
  TensorPtr y = x ^ R(3);
  Tensor::backward(y);

  REQUIRE_CMPLX(GET_COMPLEX(y), R(8));
  REQUIRE_CMPLX(GET_COMPLEX(x->grad), R(12));
}

TEST_CASE("test_real_scalar_exp") {
  TensorPtr x = std::make_shared<RealScalar>(R(3), true, TEST_DTAG);
  TensorPtr y = R(2) ^ x;
  Tensor::backward(y);

  REQUIRE_FLOAT(GET_REAL(y), R(8));
  REQUIRE_FLOAT(GET_REAL(x->grad), R(8 * std::log(2)));
}

TEST_CASE("test_complex_scalar_exp") {
  TensorPtr x = std::make_shared<ComplexScalar>(complex(R(3)), true, TEST_DTAG);
  TensorPtr y = R(2) ^ x;
  Tensor::backward(y);

  REQUIRE_CMPLX(GET_COMPLEX(y), complex(R(8)));
  REQUIRE_CMPLX(GET_COMPLEX(x->grad), complex(R(8 * std::log(2))));
}

TEST_CASE("test_real_scalar_log") {
  TensorPtr x = std::make_shared<RealScalar>(R(8), true, TEST_DTAG);
  TensorPtr y = Tensor::log(x, R(2));
  Tensor::backward(y);

  REQUIRE_FLOAT(GET_REAL(y), R(3));
  REQUIRE_FLOAT(GET_REAL(x->grad), R(1 / (8 * std::log(2))));
}

TEST_CASE("test_complex_scalar_log") {
  TensorPtr x =
      std::make_shared<ComplexScalar>(complex((real1)8.0f), true, TEST_DTAG);
  TensorPtr y = Tensor::log(x, R(2));
  Tensor::backward(y);

  REQUIRE_CMPLX(GET_COMPLEX(y), complex(R(3)));
  REQUIRE_CMPLX(GET_COMPLEX(x->grad), complex(R(1 / (8 * std::log(2)))));
}

TEST_CASE("test_real_scalar_add") {
  TensorPtr x = std::make_shared<RealScalar>(R(2), true, TEST_DTAG);
  TensorPtr y = std::make_shared<RealScalar>(R(3), true, TEST_DTAG);
  TensorPtr z = x + y;
  Tensor::backward(z);

  REQUIRE(GET_REAL(z) == R(5));
  REQUIRE(GET_REAL(x->grad) == R(1));
  REQUIRE(GET_REAL(y->grad) == R(1));
}

TEST_CASE("test_complex_scalar_add") {
  TensorPtr x = std::make_shared<ComplexScalar>(complex(R(2)), true, TEST_DTAG);
  TensorPtr y = std::make_shared<ComplexScalar>(complex(R(3)), true, TEST_DTAG);
  TensorPtr z = x + y;
  Tensor::backward(z);

  REQUIRE_CMPLX(GET_COMPLEX(z), R(5));
  REQUIRE_CMPLX(GET_COMPLEX(x->grad), R(1));
  REQUIRE_CMPLX(GET_COMPLEX(y->grad), R(1));
}

TEST_CASE("test_mixed_scalar_add") {
  TensorPtr x = std::make_shared<RealScalar>(R(2), true, TEST_DTAG);
  TensorPtr y = std::make_shared<ComplexScalar>(complex(R(3)), true, TEST_DTAG);
  TensorPtr z = x + y;
  Tensor::backward(z);

  REQUIRE_CMPLX(GET_COMPLEX(z), R(5));
  REQUIRE_CMPLX(GET_COMPLEX(x->grad), R(1));
  REQUIRE_CMPLX(GET_COMPLEX(y->grad), R(1));
}

TEST_CASE("test_mixed_scalar_add_in_place") {
  TensorPtr x =
      std::make_shared<ComplexScalar>(complex(R(2)), false, TEST_DTAG);
  TensorPtr y = std::make_shared<RealScalar>(R(3), false, TEST_DTAG);
  Weed::add_in_place(*(x.get()), *(y.get()));

  REQUIRE_CMPLX(GET_COMPLEX(x), R(5));
}

TEST_CASE("test_real_scalar_add_chain") {
  TensorPtr x = std::make_shared<RealScalar>(R(2), true, TEST_DTAG);
  TensorPtr y = std::make_shared<RealScalar>(R(3), true, TEST_DTAG);
  TensorPtr z = std::make_shared<RealScalar>(R(4), true, TEST_DTAG);
  TensorPtr w = x + y;
  TensorPtr i = w + z;
  Tensor::backward(i);

  REQUIRE(GET_REAL(i) == R(9));
  REQUIRE(GET_REAL(x->grad) == R(1));
  REQUIRE(GET_REAL(y->grad) == R(1));
}

TEST_CASE("test_real_scalar_add_sparse") {
  RealSparseVector xvec;
  xvec[2] = R(2);

  ComplexSparseVector yvec;
  yvec[1] = R(1);

  TensorPtr x = std::make_shared<Tensor>(xvec, std::vector<tcapint>{3}, false);
  TensorPtr y = std::make_shared<Tensor>(yvec, std::vector<tcapint>{3}, false);
  TensorPtr z = x + y;

  ComplexStorage *zs = static_cast<ComplexStorage *>(z->storage.get());
  REQUIRE_CMPLX((*zs)[0], R(0));
  REQUIRE_CMPLX((*zs)[1], R(1));
  REQUIRE_CMPLX((*zs)[2], R(2));
}

TEST_CASE("test_real_scalar_sub") {
  TensorPtr x = std::make_shared<RealScalar>(R(2), true, TEST_DTAG);
  TensorPtr y = std::make_shared<RealScalar>(R(3), true, TEST_DTAG);
  TensorPtr z = x - y;
  Tensor::backward(z);

  REQUIRE(GET_REAL(z) == R(-1));
  REQUIRE(GET_REAL(x->grad) == R(1));
  REQUIRE(GET_REAL(y->grad) == R(-1));
}

TEST_CASE("test_complex_scalar_sub") {
  TensorPtr x = std::make_shared<ComplexScalar>(complex(R(2)), true, TEST_DTAG);
  TensorPtr y = std::make_shared<ComplexScalar>(complex(R(3)), true, TEST_DTAG);
  TensorPtr z = x - y;
  Tensor::backward(z);

  REQUIRE_CMPLX(GET_COMPLEX(z), R(-1));
  REQUIRE_CMPLX(GET_COMPLEX(x->grad), R(1));
  REQUIRE_CMPLX(GET_COMPLEX(y->grad), R(-1));
}

TEST_CASE("test_mixed_scalar_sub") {
  TensorPtr x = std::make_shared<RealScalar>(R(2), true, TEST_DTAG);
  TensorPtr y = std::make_shared<ComplexScalar>(complex(R(3)), true, TEST_DTAG);
  TensorPtr z = x - y;
  Tensor::backward(z);

  REQUIRE_CMPLX(GET_COMPLEX(z), R(-1));
  REQUIRE_CMPLX(GET_COMPLEX(x->grad), R(1));
  REQUIRE_CMPLX(GET_COMPLEX(y->grad), R(-1));

  x = std::make_shared<ComplexScalar>(complex(R(2)), true, TEST_DTAG);
  y = std::make_shared<RealScalar>(R(3), true, TEST_DTAG);
  z = x - y;
  Tensor::backward(z);

  REQUIRE_CMPLX(GET_COMPLEX(z), R(-1));
  REQUIRE_CMPLX(GET_COMPLEX(x->grad), R(1));
  REQUIRE_CMPLX(GET_COMPLEX(y->grad), R(-1));
}

TEST_CASE("test_mixed_scalar_sub_in_place") {
  TensorPtr x =
      std::make_shared<ComplexScalar>(complex(R(2)), false, TEST_DTAG);
  TensorPtr y = std::make_shared<RealScalar>(R(3), false, TEST_DTAG);
  Weed::sub_in_place(*(x.get()), *(y.get()));

  REQUIRE_CMPLX(GET_COMPLEX(x), R(-1));
}

TEST_CASE("test_real_scalar_sub_sparse") {
  RealSparseVector xvec;
  xvec[1] = R(2);

  RealSparseVector yvec;
  yvec[1] = R(1);

  TensorPtr x = std::make_shared<Tensor>(xvec, std::vector<tcapint>{3}, false);
  TensorPtr y = std::make_shared<Tensor>(yvec, std::vector<tcapint>{3}, false);
  TensorPtr z = x - y;

  RealStorage *zs = static_cast<RealStorage *>(z->storage.get());
  REQUIRE((*zs)[0] == R(0));
  REQUIRE((*zs)[1] == R(1));
  REQUIRE((*zs)[2] == R(0));
}

TEST_CASE("test_real_scalar_mul") {
  TensorPtr x = std::make_shared<RealScalar>(R(2), true, TEST_DTAG);
  TensorPtr y = std::make_shared<RealScalar>(R(3), true, TEST_DTAG);
  TensorPtr z = x * y;
  Tensor::backward(z);

  REQUIRE(GET_REAL(z) == R(6));
  REQUIRE(GET_REAL(x->grad) == R(3));
  REQUIRE(GET_REAL(y->grad) == R(2));
}

TEST_CASE("test_complex_scalar_mul") {
  TensorPtr x = std::make_shared<ComplexScalar>(complex(R(2)), true, TEST_DTAG);
  TensorPtr y = std::make_shared<ComplexScalar>(complex(R(3)), true, TEST_DTAG);
  TensorPtr z = x * y;
  Tensor::backward(z);

  REQUIRE_CMPLX(GET_COMPLEX(z), complex(R(6)));
  REQUIRE_CMPLX(GET_COMPLEX(x->grad), complex(R(3)));
  REQUIRE_CMPLX(GET_COMPLEX(y->grad), complex(R(2)));
}

TEST_CASE("test_mixed_scalar_mul") {
  TensorPtr x = std::make_shared<RealScalar>(R(2), true, TEST_DTAG);
  TensorPtr y = std::make_shared<ComplexScalar>(complex(R(3)), true, TEST_DTAG);
  TensorPtr z = x * y;
  Tensor::backward(z);

  REQUIRE_CMPLX(GET_COMPLEX(z), complex(R(6)));
  REQUIRE_CMPLX(GET_COMPLEX(x->grad), complex(R(3)));
  REQUIRE_CMPLX(GET_COMPLEX(y->grad), complex(R(2)));
}

TEST_CASE("test_real_scalar_mul_sparse") {
  RealSparseVector xvec;
  xvec[1] = R(2);
  xvec[2] = R(1);

  RealSparseVector yvec;
  yvec[1] = R(1);

  TensorPtr x = std::make_shared<Tensor>(xvec, std::vector<tcapint>{3}, false);
  TensorPtr y = std::make_shared<Tensor>(yvec, std::vector<tcapint>{3}, false);
  TensorPtr z = x * y;

  RealStorage *zs = static_cast<RealStorage *>(z->storage.get());
  REQUIRE((*zs)[0] == R(0));
  REQUIRE((*zs)[1] == R(2));
  REQUIRE((*zs)[2] == R(0));
}

TEST_CASE("test_real_scalar_div") {
  TensorPtr x = std::make_shared<RealScalar>(R(4), true, TEST_DTAG);
  TensorPtr y = std::make_shared<RealScalar>(R(2), true, TEST_DTAG);
  TensorPtr z = x / y;
  Tensor::backward(z);

  REQUIRE(GET_REAL(z) == R(2));
  REQUIRE(GET_REAL(x->grad) == R(0.5f));
  REQUIRE(GET_REAL(y->grad) == R(-1));
}

TEST_CASE("test_complex_scalar_div") {
  TensorPtr x = std::make_shared<ComplexScalar>(complex(R(4)), true, TEST_DTAG);
  TensorPtr y = std::make_shared<ComplexScalar>(complex(R(2)), true, TEST_DTAG);
  TensorPtr z = x / y;
  Tensor::backward(z);

  REQUIRE_CMPLX(GET_COMPLEX(z), R(2));
  REQUIRE_CMPLX(GET_COMPLEX(x->grad), R(0.5f));
  REQUIRE_CMPLX(GET_COMPLEX(y->grad), R(-1));
}

TEST_CASE("test_mixed_scalar_div") {
  TensorPtr x = std::make_shared<RealScalar>(R(4), true, TEST_DTAG);
  TensorPtr y = std::make_shared<ComplexScalar>(complex(R(2)), true, TEST_DTAG);
  TensorPtr z = x / y;
  Tensor::backward(z);

  REQUIRE_CMPLX(GET_COMPLEX(z), R(2));
  REQUIRE_CMPLX(GET_COMPLEX(x->grad), R(0.5f));
  REQUIRE_CMPLX(GET_COMPLEX(y->grad), R(-1));

  x = std::make_shared<ComplexScalar>(complex(R(4)), true, TEST_DTAG);
  y = std::make_shared<RealScalar>(R(2), true, TEST_DTAG);
  z = x / y;
  Tensor::backward(z);

  REQUIRE_CMPLX(GET_COMPLEX(z), R(2));
  REQUIRE_CMPLX(GET_COMPLEX(x->grad), R(0.5f));
  REQUIRE_CMPLX(GET_COMPLEX(y->grad), R(-1));
}

TEST_CASE("test_real_scalar_div_sparse") {
  RealSparseVector xvec;
  xvec[1] = R(4);
  RealSparseVector yvec;
  yvec[0] = R(2);
  yvec[1] = R(2);
  yvec[2] = R(2);

  TensorPtr x = std::make_shared<Tensor>(xvec, std::vector<tcapint>{3}, false);
  TensorPtr y = std::make_shared<Tensor>(yvec, std::vector<tcapint>{3}, false);
  TensorPtr z = x / y;

  RealStorage *zs = static_cast<RealStorage *>(z->storage.get());
  REQUIRE((*zs)[0] == R(0));
  REQUIRE((*zs)[1] == R(2));
  REQUIRE((*zs)[2] == R(0));
}

TEST_CASE("test_real_broadcast_mul") {
  TensorPtr x = std::make_shared<RealScalar>(R(2), true, TEST_DTAG);
  TensorPtr y = std::make_shared<Tensor>(
      std::vector<real1>{R(3), R(4)}, std::vector<tcapint>{2}, true, TEST_DTAG);
  TensorPtr z = x * y;
  Tensor::backward(z);

  REQUIRE(GET_REAL((*(z.get()))[0]) == R(6));
  REQUIRE(GET_REAL((*(z.get()))[1]) == R(8));
  REQUIRE(GET_REAL(x->grad) == R(7));
}

TEST_CASE("test_complex_broadcast_mul") {
  TensorPtr x = std::make_shared<ComplexScalar>(complex(R(2)), true, TEST_DTAG);
  TensorPtr y =
      std::make_shared<Tensor>(std::vector<complex>{R(3), R(4)},
                               std::vector<tcapint>{2}, true, TEST_DTAG);
  TensorPtr z = x * y;
  Tensor::backward(z);

  REQUIRE_CMPLX(GET_COMPLEX((*(z.get()))[0]), R(6));
  REQUIRE_CMPLX(GET_COMPLEX((*(z.get()))[1]), R(8));
  REQUIRE_CMPLX(GET_COMPLEX(x->grad), R(7));
}

TEST_CASE("test_mixed_broadcast_mul") {
  TensorPtr x = std::make_shared<ComplexScalar>(complex(R(2)), true, TEST_DTAG);
  TensorPtr y = std::make_shared<Tensor>(
      std::vector<real1>{R(3), R(4)}, std::vector<tcapint>{2}, true, TEST_DTAG);
  TensorPtr z = x * y;
  Tensor::backward(z);

  REQUIRE_CMPLX(GET_COMPLEX((*(z.get()))[0]), R(6));
  REQUIRE_CMPLX(GET_COMPLEX((*(z.get()))[1]), R(8));
  REQUIRE_CMPLX(GET_REAL(x->grad), complex(R(7)));
}

TEST_CASE("test_real_matmul") {
  TensorPtr x =
      std::make_shared<Tensor>(std::vector<real1>{R(2), R(3)},
                               std::vector<tcapint>{1, 2}, false, TEST_DTAG);
  TensorPtr y =
      std::make_shared<Tensor>(std::vector<real1>{R(4), R(5)},
                               std::vector<tcapint>{2, 1}, false, TEST_DTAG);
  TensorPtr z = x >> y;

  REQUIRE(GET_REAL((*(z.get()))[0]) == R(23));

  x = std::make_shared<Tensor>(std::vector<real1>{R(2), R(3)},
                               std::vector<tcapint>{2, 1}, false, TEST_DTAG);
  y = std::make_shared<Tensor>(std::vector<real1>{R(4), R(5)},
                               std::vector<tcapint>{1, 2}, false, TEST_DTAG);
  z = x >> y;

  REQUIRE(GET_REAL((*(*(z.get()))[0])[0]) == R(8));
  REQUIRE(GET_REAL((*(*(z.get()))[0])[1]) == R(12));
  REQUIRE(GET_REAL((*(*(z.get()))[1])[0]) == R(10));
  REQUIRE(GET_REAL((*(*(z.get()))[1])[1]) == R(15));
}

TEST_CASE("test_complex_matmul") {
  TensorPtr x =
      std::make_shared<Tensor>(std::vector<complex>{R(2), R(3)},
                               std::vector<tcapint>{1, 2}, false, TEST_DTAG);
  TensorPtr y =
      std::make_shared<Tensor>(std::vector<complex>{R(4), R(5)},
                               std::vector<tcapint>{2, 1}, false, TEST_DTAG);
  TensorPtr z = x >> y;

  REQUIRE_CMPLX(GET_COMPLEX((*(z.get()))[0]), R(23));

  x = std::make_shared<Tensor>(std::vector<complex>{R(2), R(3)},
                               std::vector<tcapint>{2, 1}, false, TEST_DTAG);
  y = std::make_shared<Tensor>(std::vector<complex>{R(4), R(5)},
                               std::vector<tcapint>{1, 2}, false, TEST_DTAG);
  z = x >> y;

  REQUIRE_CMPLX(GET_COMPLEX((*(*(z.get()))[0])[0]), R(8));
  REQUIRE_CMPLX(GET_COMPLEX((*(*(z.get()))[0])[1]), R(12));
  REQUIRE_CMPLX(GET_COMPLEX((*(*(z.get()))[1])[0]), R(10));
  REQUIRE_CMPLX(GET_COMPLEX((*(*(z.get()))[1])[1]), R(15));
}

TEST_CASE("test_mixed_matmul") {
  TensorPtr x =
      std::make_shared<Tensor>(std::vector<real1>{R(2), R(3)},
                               std::vector<tcapint>{1, 2}, false, TEST_DTAG);
  TensorPtr y =
      std::make_shared<Tensor>(std::vector<complex>{R(4), R(5)},
                               std::vector<tcapint>{2, 1}, false, TEST_DTAG);
  TensorPtr z = x >> y;

  REQUIRE_CMPLX(GET_COMPLEX((*(z.get()))[0]), R(23));

  x = std::make_shared<Tensor>(std::vector<complex>{R(2), R(3)},
                               std::vector<tcapint>{1, 2}, false, TEST_DTAG);
  y = std::make_shared<Tensor>(std::vector<real1>{R(4), R(5)},
                               std::vector<tcapint>{2, 1}, false, TEST_DTAG);
  z = y << x;

  REQUIRE_CMPLX(GET_COMPLEX((*(z.get()))[0]), R(23));

  REQUIRE_CMPLX(GET_COMPLEX((*(z.get()))[0]), R(23));

  x = std::make_shared<Tensor>(std::vector<real1>{R(2), R(3)},
                               std::vector<tcapint>{2, 1}, false, TEST_DTAG);
  y = std::make_shared<Tensor>(std::vector<complex>{R(4), R(5)},
                               std::vector<tcapint>{1, 2}, false, TEST_DTAG);
  z = y << x;

  REQUIRE_CMPLX(GET_COMPLEX((*(*(z.get()))[0])[0]), R(8));
  REQUIRE_CMPLX(GET_COMPLEX((*(*(z.get()))[0])[1]), R(12));
  REQUIRE_CMPLX(GET_COMPLEX((*(*(z.get()))[1])[0]), R(10));
  REQUIRE_CMPLX(GET_COMPLEX((*(*(z.get()))[1])[1]), R(15));

  x = std::make_shared<Tensor>(std::vector<complex>{R(2), R(3)},
                               std::vector<tcapint>{2, 1}, false, TEST_DTAG);
  y = std::make_shared<Tensor>(std::vector<real1>{R(4), R(5)},
                               std::vector<tcapint>{1, 2}, false, TEST_DTAG);
  z = x >> y;

  REQUIRE_CMPLX(GET_COMPLEX((*(*(z.get()))[0])[0]), R(8));
  REQUIRE_CMPLX(GET_COMPLEX((*(*(z.get()))[0])[1]), R(12));
  REQUIRE_CMPLX(GET_COMPLEX((*(*(z.get()))[1])[0]), R(10));
  REQUIRE_CMPLX(GET_COMPLEX((*(*(z.get()))[1])[1]), R(15));
}

TEST_CASE("test_softmax_forward_sums_to_one") {
  // softmax output must be a probability distribution (sum == 1)
  TensorPtr x =
      std::make_shared<Tensor>(std::vector<real1>{R(1), R(2), R(3)},
                               std::vector<tcapint>{3}, false, TEST_DTAG);
  TensorPtr y = Tensor::softmax(x, 0);

  RealStorage *ys = static_cast<RealStorage *>(y->storage.get());
  real1_f sum = (real1_f)(*ys)[0] + (real1_f)(*ys)[1] + (real1_f)(*ys)[2];
  REQUIRE_FLOAT(sum, 1.0f);
}

TEST_CASE("test_softmax_forward_order_preserving") {
  // larger input => larger output probability
  TensorPtr x =
      std::make_shared<Tensor>(std::vector<real1>{R(1), R(3), R(2)},
                               std::vector<tcapint>{3}, false, TEST_DTAG);
  TensorPtr y = Tensor::softmax(x, 0);

  RealStorage *ys = static_cast<RealStorage *>(y->storage.get());
  REQUIRE((real1_f)(*ys)[1] > (real1_f)(*ys)[2]);
  REQUIRE((real1_f)(*ys)[2] > (real1_f)(*ys)[0]);
}

TEST_CASE("test_softmax_forward_numerical_stability") {
  // large inputs must not produce inf/nan
  TensorPtr x =
      std::make_shared<Tensor>(std::vector<real1>{R(1000), R(1001), R(1002)},
                               std::vector<tcapint>{3}, false, TEST_DTAG);
  TensorPtr y = Tensor::softmax(x, 0);

  RealStorage *ys = static_cast<RealStorage *>(y->storage.get());
  real1_f sum = (real1_f)(*ys)[0] + (real1_f)(*ys)[1] + (real1_f)(*ys)[2];
  REQUIRE(std::isfinite(sum));
  REQUIRE_FLOAT(sum, 1.0f);
}

TEST_CASE("test_softmax_forward_uniform_input") {
  // equal inputs => equal outputs
  TensorPtr x =
      std::make_shared<Tensor>(std::vector<real1>{R(2), R(2), R(2)},
                               std::vector<tcapint>{3}, false, TEST_DTAG);
  TensorPtr y = Tensor::softmax(x, 0);

  RealStorage *ys = static_cast<RealStorage *>(y->storage.get());
  REQUIRE_FLOAT((real1_f)(*ys)[0], 1.0f / 3.0f);
  REQUIRE_FLOAT((real1_f)(*ys)[1], 1.0f / 3.0f);
  REQUIRE_FLOAT((real1_f)(*ys)[2], 1.0f / 3.0f);
}

TEST_CASE("test_softmax_forward_known_values") {
  // softmax([0, 1]) = [e^0/(e^0+e^1), e^1/(e^0+e^1)]
  TensorPtr x =
      std::make_shared<Tensor>(std::vector<real1>{R(0), R(1)},
                               std::vector<tcapint>{2}, false, TEST_DTAG);
  TensorPtr y = Tensor::softmax(x, 0);

  RealStorage *ys = static_cast<RealStorage *>(y->storage.get());
  const real1_f denom = 1.0f + std::exp(1.0f);
  REQUIRE_FLOAT((real1_f)(*ys)[0], 1.0f / denom);
  REQUIRE_FLOAT((real1_f)(*ys)[1], std::exp(1.0f) / denom);
}

TEST_CASE("test_softmax_backward_gradient_sum_zero") {
  // sum of softmax input gradients == 0 (Jacobian row sums to zero)
  TensorPtr x =
      std::make_shared<Tensor>(std::vector<real1>{R(1), R(2), R(3)},
                               std::vector<tcapint>{3}, true, TEST_DTAG);
  TensorPtr y = Tensor::softmax(x, 0);
  TensorPtr loss = Tensor::sum(y);
  Tensor::backward(loss);

  RealStorage *xg = static_cast<RealStorage *>(x->grad->storage.get());
  real1_f gsum = (real1_f)(*xg)[0] + (real1_f)(*xg)[1] + (real1_f)(*xg)[2];
  REQUIRE_FLOAT(gsum, 0.0f);
}

TEST_CASE("test_softmax_backward_gradient_values") {
  // for loss = sum(softmax(x)), gradient = softmax(x) * (1 - softmax(x))
  // but summed: dx_i = s_i - s_i * sum(s) = s_i - s_i = 0 already covered
  // use loss = softmax(x)[1] to get a non-trivial gradient
  TensorPtr x = std::make_shared<Tensor>(
      std::vector<real1>{R(0), R(0)}, std::vector<tcapint>{2}, true, TEST_DTAG);
  TensorPtr y = Tensor::softmax(x, 0);
  // pick element [1] as scalar loss via slice
  TensorPtr loss = Tensor::sum(Tensor::slice(y, 0, 1, 1));
  Tensor::backward(loss);

  // softmax([0,0]) = [0.5, 0.5]
  // d/dx_0 of s_1 = -s_0 * s_1 = -0.25
  // d/dx_1 of s_1 =  s_1*(1-s_1) = 0.25
  RealStorage *xg = static_cast<RealStorage *>(x->grad->storage.get());
  REQUIRE_FLOAT((real1_f)(*xg)[0], -0.25f);
  REQUIRE_FLOAT((real1_f)(*xg)[1], 0.25f);
}

TEST_CASE("test_softmax_axis1") {
  // 2x3 matrix, softmax along axis 1 (each row sums to 1)
  TensorPtr x = std::make_shared<Tensor>(
      std::vector<real1>{R(1), R(2), R(3), R(4), R(5), R(6)},
      std::vector<tcapint>{2, 3}, false, TEST_DTAG);
  TensorPtr y = Tensor::softmax(x, 1);

  RealStorage *ys = static_cast<RealStorage *>(y->storage.get());
  // col-major layout: element [r, c] is at index r + c*nrows
  // row 0: elements at indices 0, 2, 4
  real1_f row0_sum = (real1_f)(*ys)[0] + (real1_f)(*ys)[2] + (real1_f)(*ys)[4];
  // row 1: elements at indices 1, 3, 5
  real1_f row1_sum = (real1_f)(*ys)[1] + (real1_f)(*ys)[3] + (real1_f)(*ys)[5];
  REQUIRE_FLOAT(row0_sum, 1.0f);
  REQUIRE_FLOAT(row1_sum, 1.0f);
}

TEST_CASE("test_logsoftmax_forward_known_values") {
  // logsoftmax([0,1]) = log(softmax([0,1]))
  TensorPtr x =
      std::make_shared<Tensor>(std::vector<real1>{R(0), R(1)},
                               std::vector<tcapint>{2}, false, TEST_DTAG);
  TensorPtr y = Tensor::logsoftmax(x, 0);

  RealStorage *ys = static_cast<RealStorage *>(y->storage.get());
  const real1_f denom = 1.0f + std::exp(1.0f);
  REQUIRE_FLOAT((real1_f)(*ys)[0], std::log(1.0f / denom));
  REQUIRE_FLOAT((real1_f)(*ys)[1], std::log(std::exp(1.0f) / denom));
}

TEST_CASE("test_logsoftmax_forward_all_nonpositive") {
  // log-probabilities must all be <= 0
  TensorPtr x =
      std::make_shared<Tensor>(std::vector<real1>{R(1), R(2), R(3)},
                               std::vector<tcapint>{3}, false, TEST_DTAG);
  TensorPtr y = Tensor::logsoftmax(x, 0);

  RealStorage *ys = static_cast<RealStorage *>(y->storage.get());
  REQUIRE((real1_f)(*ys)[0] <= 0.0f);
  REQUIRE((real1_f)(*ys)[1] <= 0.0f);
  REQUIRE((real1_f)(*ys)[2] <= 0.0f);
}

TEST_CASE("test_logsoftmax_forward_matches_log_softmax") {
  // logsoftmax(x) must equal log(softmax(x)) element-wise
  TensorPtr x =
      std::make_shared<Tensor>(std::vector<real1>{R(1), R(2), R(3)},
                               std::vector<tcapint>{3}, false, TEST_DTAG);
  TensorPtr y_ls = Tensor::logsoftmax(x, 0);
  TensorPtr y_s = Tensor::softmax(x, 0);
  TensorPtr y_log_s = Tensor::log(y_s);

  RealStorage *ls = static_cast<RealStorage *>(y_ls->storage.get());
  RealStorage *log_s = static_cast<RealStorage *>(y_log_s->storage.get());
  REQUIRE_FLOAT((real1_f)(*ls)[0], (real1_f)(*log_s)[0]);
  REQUIRE_FLOAT((real1_f)(*ls)[1], (real1_f)(*log_s)[1]);
  REQUIRE_FLOAT((real1_f)(*ls)[2], (real1_f)(*log_s)[2]);
}

TEST_CASE("test_logsoftmax_forward_numerical_stability") {
  // large inputs must not produce inf/nan
  TensorPtr x =
      std::make_shared<Tensor>(std::vector<real1>{R(1000), R(1001), R(1002)},
                               std::vector<tcapint>{3}, false, TEST_DTAG);
  TensorPtr y = Tensor::logsoftmax(x, 0);

  RealStorage *ys = static_cast<RealStorage *>(y->storage.get());
  REQUIRE(std::isfinite((real1_f)(*ys)[0]));
  REQUIRE(std::isfinite((real1_f)(*ys)[1]));
  REQUIRE(std::isfinite((real1_f)(*ys)[2]));
}

TEST_CASE("test_logsoftmax_backward_gradient_sum") {
  // for loss = sum(logsoftmax(x)), dx_i = 1 - n*softmax(x)_i
  // so sum(dx) = n - n = 0
  TensorPtr x =
      std::make_shared<Tensor>(std::vector<real1>{R(1), R(2), R(3)},
                               std::vector<tcapint>{3}, true, TEST_DTAG);
  TensorPtr y = Tensor::logsoftmax(x, 0);
  TensorPtr loss = Tensor::sum(y);
  Tensor::backward(loss);

  RealStorage *xg = static_cast<RealStorage *>(x->grad->storage.get());
  real1_f gsum = (real1_f)(*xg)[0] + (real1_f)(*xg)[1] + (real1_f)(*xg)[2];
  REQUIRE_FLOAT(gsum, 0.0f);
}

TEST_CASE("test_logsoftmax_backward_gradient_values") {
  // loss = logsoftmax([0,0])[0]
  // d/dx_0 of lsm_0 = 1 - s_0 =  0.5
  // d/dx_1 of lsm_0 =   - s_1 = -0.5
  TensorPtr x = std::make_shared<Tensor>(
      std::vector<real1>{R(0), R(0)}, std::vector<tcapint>{2}, true, TEST_DTAG);
  TensorPtr y = Tensor::logsoftmax(x, 0);
  TensorPtr loss = Tensor::sum(Tensor::slice(y, 0, 0, 1));
  Tensor::backward(loss);

  RealStorage *xg = static_cast<RealStorage *>(x->grad->storage.get());
  REQUIRE_FLOAT((real1_f)(*xg)[0], 0.5f);
  REQUIRE_FLOAT((real1_f)(*xg)[1], -0.5f);
}

TEST_CASE("test_logsoftmax_axis1") {
  // 2x3 matrix, logsoftmax along axis 1; each row's exp-sum must == 1
  TensorPtr x = std::make_shared<Tensor>(
      std::vector<real1>{R(1), R(2), R(3), R(4), R(5), R(6)},
      std::vector<tcapint>{2, 3}, false, TEST_DTAG);
  TensorPtr y = Tensor::logsoftmax(x, 1);

  RealStorage *ys = static_cast<RealStorage *>(y->storage.get());
  // col-major: row 0 at indices 0, 2, 4; row 1 at indices 1, 3, 5
  real1_f row0_expsum = std::exp((real1_f)(*ys)[0]) +
                        std::exp((real1_f)(*ys)[2]) +
                        std::exp((real1_f)(*ys)[4]);
  real1_f row1_expsum = std::exp((real1_f)(*ys)[1]) +
                        std::exp((real1_f)(*ys)[3]) +
                        std::exp((real1_f)(*ys)[5]);
  REQUIRE_FLOAT(row0_expsum, 1.0f);
  REQUIRE_FLOAT(row1_expsum, 1.0f);
}

TEST_CASE("test_matmul_gradient_sum_loss") {
  using namespace Weed;

  // A: 2x3 (column-major)
  TensorPtr A = std::make_shared<Tensor>(
      std::vector<real1>{R(1), R(2), R(3), R(4), R(5), R(6)},
      std::vector<tcapint>{2, 3}, true, TEST_DTAG);

  // B: 3x2 (column-major)
  TensorPtr B = std::make_shared<Tensor>(
      std::vector<real1>{R(7), R(8), R(9), R(10), R(11), R(12)},
      std::vector<tcapint>{3, 2}, true, TEST_DTAG);

  TensorPtr C = A >> B;
  TensorPtr L = Tensor::sum(C);

  Tensor::backward(L);

  RealStorage *Ag = static_cast<RealStorage *>(A->grad->storage.get());
  REQUIRE((*Ag)[0] == R(17));
  REQUIRE((*Ag)[1] == R(17));
  REQUIRE((*Ag)[2] == R(19));
  REQUIRE((*Ag)[3] == R(19));
  REQUIRE((*Ag)[4] == R(21));
  REQUIRE((*Ag)[5] == R(21));

  RealStorage *Bg = static_cast<RealStorage *>(B->grad->storage.get());
  REQUIRE((*Bg)[0] == R(3));
  REQUIRE((*Bg)[1] == R(7));
  REQUIRE((*Bg)[2] == R(11));
  REQUIRE((*Bg)[3] == R(3));
  REQUIRE((*Bg)[4] == R(7));
  REQUIRE((*Bg)[5] == R(11));
}

// Flat (column-major) read of a real tensor, materializing any view
static std::vector<real1_f> to_vector(TensorPtr t) {
  // (Read on the CPU, whichever device the tensor is on.)
  TensorPtr c = Tensor::contiguous(Tensor::detach(t)->cast(DeviceTag::CPU));
  RealTensor *r = static_cast<RealTensor *>(c.get());
  const tcapint n = c->get_broadcast_size();
  std::vector<real1_f> v(n);
  for (tcapint i = 0U; i < n; ++i) {
    v[i] = (real1_f)(*r)[i];
  }

  return v;
}

TEST_CASE("test_linear_bias_broadcast_is_not_stale") {
  // A bias that was once broadcast against (1, 4, out) must not force a later
  // (1, 1, in) input to be broadcast up to (1, 4, out).
  LinearPtr l =
      std::make_shared<Linear>(2, 3, true, true, DType::REAL, TEST_DTAG);
  l->eval();
  TensorPtr x4 = std::make_shared<Tensor>(
      std::vector<real1>{R(1), R(2), R(3), R(4), R(5), R(6), R(7), R(8)},
      std::vector<tcapint>{1, 4, 2}, false, TEST_DTAG);
  TensorPtr y4 = l->forward(x4);
  REQUIRE(y4->shape == std::vector<tcapint>{1, 4, 3});

  // Same values as token 0 of x4
  TensorPtr x1 =
      std::make_shared<Tensor>(std::vector<real1>{R(1), R(5)},
                               std::vector<tcapint>{1, 1, 2}, false, TEST_DTAG);
  TensorPtr y1 = l->forward(x1);
  REQUIRE(y1->shape == std::vector<tcapint>{1, 1, 3});

  const std::vector<real1_f> v4 = to_vector(y4);
  const std::vector<real1_f> v1 = to_vector(y1);
  for (tcapint o = 0U; o < 3U; ++o) {
    REQUIRE_FLOAT(v1[o], v4[4U * o]);
  }
}

TEST_CASE("test_positional_encoding_values") {
  const tcapint max_len = 5U;
  const tcapint d_model = 6U;
  const real1_f pos_val = 100.0f;
  PositionalEncoding pe(max_len, d_model, pos_val, TEST_DTAG);

  const tcapint T = 4U;
  TensorPtr x =
      Tensor::zeros({1U, T, d_model}, false, false, DType::REAL, TEST_DTAG);
  const std::vector<real1_f> v = to_vector(pe.forward(x));
  for (tcapint pos = 0U; pos < T; ++pos) {
    for (tcapint i = 0U; i < (d_model >> 1U); ++i) {
      const double angle = pos / std::pow((double)pos_val, (2.0 * i) / d_model);
      // (0, pos, c) is at flat (column-major) index pos + T * c
      REQUIRE_FLOAT(v[pos + T * (2U * i)], (real1_f)std::cos(angle));
      REQUIRE_FLOAT(v[pos + T * (2U * i + 1U)], (real1_f)std::sin(angle));
    }
  }
}

static SymbolTensorPtr token_tensor(const std::vector<symint> &tokens,
                                    const size_t start, const size_t len) {
  return std::make_shared<SymbolTensor>(
      std::vector<symint>(tokens.begin() + start, tokens.begin() + start + len),
      std::vector<tcapint>{1U, (tcapint)len}, false, TEST_DTAG);
}

// Embedding with deterministic, distinct, nonzero rows
static EmbeddingPtr test_embedding(const tcapint vocab, const tcapint d_model) {
  EmbeddingPtr e =
      std::make_shared<Embedding>(vocab, d_model, DType::REAL, TEST_DTAG);
  std::vector<real1> w(vocab * d_model);
  for (tcapint i = 0U; i < (vocab * d_model); ++i) {
    w[i] = (real1)std::sin(0.7 + 1.3 * (double)i);
  }
  e->weight = std::make_shared<Parameter>(
      w, std::vector<tcapint>{vocab, d_model}, TEST_DTAG);

  return e;
}

// Feed "tokens" in chunks through the KV cache, and compare every position's
// output with a single full-sequence pass.
static void check_kv_cache_matches_full(Sequential &model,
                                        const std::vector<symint> &tokens,
                                        const std::vector<size_t> &chunks,
                                        const tcapint out_dim) {
  const tcapint T = (tcapint)tokens.size();
  model.eval();
  model.reset_cache();
  const std::vector<real1_f> full =
      to_vector(model.forward(token_tensor(tokens, 0U, tokens.size())));
  REQUIRE(full.size() == (size_t)(T * out_dim));
  REQUIRE(model.get_kv_cache_len() == T);

  model.reset_cache();
  REQUIRE(model.get_kv_cache_len() == 0U);
  size_t start = 0U;
  for (const size_t len : chunks) {
    TensorPtr y = model.forward(token_tensor(tokens, start, len));
    REQUIRE(y->shape == std::vector<tcapint>{1U, (tcapint)len, out_dim});
    const std::vector<real1_f> part = to_vector(y);
    for (size_t t = 0U; t < len; ++t) {
      for (tcapint o = 0U; o < out_dim; ++o) {
        REQUIRE_FLOAT(part[t + len * o], full[(start + t) + T * o]);
      }
    }
    start += len;
  }
  REQUIRE(start == tokens.size());
  model.reset_cache();
}

TEST_CASE("test_transformer_kv_cache_matches_full_pass") {
  const tcapint vocab = 7U, d_model = 8U, d_ff = 16U, heads = 2U, max_len = 12U;
  std::vector<ModulePtr> layers{
      test_embedding(vocab, d_model),
      std::make_shared<LearnedPositionalEncoding>(max_len, d_model, TEST_DTAG)};
  for (int i = 0; i < 2; ++i) {
    TransformerEncoderLayerPtr l = std::make_shared<TransformerEncoderLayer>(
        d_model, heads, d_ff, TEST_DTAG);
    l->self_attn->kv_quant_bits = 0; // exact KV cache
    layers.push_back(l);
  }
  layers.push_back(std::make_shared<Linear>(d_model, vocab, true, true,
                                            DType::REAL, TEST_DTAG));
  Sequential model(layers);

  const std::vector<symint> tokens{3, 1, 4, 1, 5, 2, 6, 0};
  // One token at a time after a prompt (like text generation)
  check_kv_cache_matches_full(model, tokens, {3U, 1U, 1U, 1U, 1U, 1U}, vocab);
  // One token at a time from the start
  check_kv_cache_matches_full(model, tokens, {1U, 1U, 1U, 1U, 1U, 1U, 1U, 1U},
                              vocab);
  // Several tokens at a time, continuing from a non-empty cache
  check_kv_cache_matches_full(model, tokens, {2U, 4U, 2U}, vocab);

  // The KV cache is bypassed in training mode
  model.train();
  TensorPtr y = model.forward(token_tensor(tokens, 0U, 4U));
  REQUIRE(model.get_kv_cache_len() == 0U);
  y = model.forward(token_tensor(tokens, 0U, 4U));
  REQUIRE(y->shape == std::vector<tcapint>{1U, 4U, vocab});
  model.eval();
}

TEST_CASE("test_qwen_kv_cache_matches_full_pass") {
  const tcapint vocab = 7U, d_model = 8U, d_ff = 16U, heads = 4U, kv_heads = 2U;
  std::vector<ModulePtr> layers{test_embedding(vocab, d_model)};
  for (int i = 0; i < 2; ++i) {
    QwenDecoderLayerPtr l =
        std::make_shared<QwenDecoderLayer>(d_model, heads, kv_heads, d_ff, 16U);
    l->self_attn->kv_quant_bits = 0; // exact KV cache
    layers.push_back(l);
  }
  layers.push_back(std::make_shared<Linear>(d_model, vocab, false, true,
                                            DType::REAL, TEST_DTAG));
  Sequential model(layers);

  const std::vector<symint> tokens{3, 1, 4, 1, 5, 2, 6, 0};
  check_kv_cache_matches_full(model, tokens, {3U, 1U, 1U, 1U, 1U, 1U}, vocab);
  check_kv_cache_matches_full(model, tokens, {2U, 4U, 2U}, vocab);
}

TEST_CASE("test_qk_norm_attention") {
  const tcapint vocab = 7U, d_model = 8U, d_ff = 16U, heads = 4U, kv_heads = 2U;
  std::vector<ModulePtr> layers{test_embedding(vocab, d_model)};
  for (int i = 0; i < 2; ++i) {
    QwenDecoderLayerPtr l =
        std::make_shared<QwenDecoderLayer>(d_model, heads, kv_heads, d_ff, 16U);
    l->self_attn->kv_quant_bits = 0; // exact KV cache
    RMSNormPtr q_norm = std::make_shared<RMSNorm>(2U);
    RMSNormPtr k_norm = std::make_shared<RMSNorm>(2U);
    q_norm->weight = std::make_shared<Parameter>(
        std::vector<real1>{R(1.5), R(0.7)}, std::vector<tcapint>{2U});
    k_norm->weight = std::make_shared<Parameter>(
        std::vector<real1>{R(0.5), R(2)}, std::vector<tcapint>{2U});
    l->self_attn->set_qk_norm(q_norm, k_norm);
    l->_register_params();
    layers.push_back(l);
  }
  layers.push_back(std::make_shared<Linear>(d_model, vocab, false, true,
                                            DType::REAL, TEST_DTAG));
  Sequential model(layers);

  const std::vector<symint> tokens{3, 1, 4, 1, 5, 2, 6, 0};
  check_kv_cache_matches_full(model, tokens, {3U, 1U, 1U, 1U, 1U, 1U}, vocab);
  check_kv_cache_matches_full(model, tokens, {2U, 4U, 2U}, vocab);

  // The norms are saved and loaded
  model.reset_cache();
  const std::vector<real1_f> y =
      to_vector(model.forward(token_tensor(tokens, 0U, tokens.size())));
  std::stringstream ss;
  model.save(ss);
  ModulePtr loaded = Module::load(ss);
  loaded->eval();
  REQUIRE(loaded->parameters().size() == model.parameters().size());
  const std::vector<real1_f> y2 =
      to_vector(loaded->forward(token_tensor(tokens, 0U, tokens.size())));
  REQUIRE(y.size() == y2.size());
  for (size_t i = 0U; i < y.size(); ++i) {
    REQUIRE_FLOAT(y[i], y2[i]);
  }

  // They matter to the output
  QwenDecoderLayer *l = static_cast<QwenDecoderLayer *>(layers[1].get());
  l->self_attn->set_qk_norm(nullptr, nullptr);
  model.reset_cache();
  const std::vector<real1_f> y3 =
      to_vector(model.forward(token_tensor(tokens, 0U, tokens.size())));
  real1_f diff = 0;
  for (size_t i = 0U; i < y.size(); ++i) {
    diff = std::max(diff, std::abs(y[i] - y3[i]));
  }
  REQUIRE(diff > 1e-3f);
  REQUIRE_THROWS(
      l->self_attn->set_qk_norm(std::make_shared<RMSNorm>(2U), nullptr));
}

TEST_CASE("test_quantized_kv_cache_rows") {
  // Rows like the keys of a real model: a large offset that is common to every
  // position of a stream, very different norms, and an outlier at the start
  const tcapint streams = 2U, d = 32U, positions = 100U;
  std::vector<std::vector<real1>> rows;
  std::vector<real1_f> noise; // expected size of each row, without its offset
  for (tcapint r = 0U; r < (positions * streams); ++r) {
    const tcapint s = r % streams;
    const real1_f scale =
        ((r < streams) ? 100.0f : 1.0f) * (s ? 0.01f : 1.0f) * (1U + (r % 3U));
    std::vector<real1> v(d);
    for (tcapint j = 0U; j < d; ++j) {
      const double x = std::sin(1.7 * (double)(r * d + j) + 0.3 * (double)r);
      v[j] = (real1)(scale * x + (s ? 0.05 : 5.0) * std::cos(2.1 * j));
    }
    rows.push_back(v);
    noise.push_back(scale * std::sqrt(0.5f));
  }

  const int bits[4U] = {2, 4, 6, 8};
  const real1_f tol[4U] = {0.6f, 0.2f, 0.06f, 0.02f};
  for (int b = 0; b < 4; ++b) {
    QuantizedKVCache c;
    c.allocate(positions, streams, d, bits[b]);
    for (tcapint r = 0U; r < rows.size(); ++r) {
      c.write_row(r, rows[r].data());
    }
    std::vector<real1> m(d);
    for (tcapint r = 0U; r < rows.size(); ++r) {
      c.read_row(r, m.data());
      real1_f err = 0;
      for (tcapint j = 0U; j < d; ++j) {
        const real1_f e = (real1_f)(m[j] - rows[r][j]);
        err += e * e;
      }
      err = std::sqrt(err / d);
      if (r < c.exact_rows) {
        REQUIRE(err == 0);
      } else {
        REQUIRE(err < (tol[b] * noise[r]));
      }
    }
  }

  QuantizedKVCache c;
  REQUIRE_THROWS(c.allocate(positions, streams, d, 17));
  // Shorter than the positions that are kept exactly
  c.allocate(3U, streams, d, 4);
  c.write_row(5U, rows[5U].data());
  std::vector<real1> v(d);
  c.read_row(5U, v.data());
  REQUIRE(v == rows[5U]);
}

TEST_CASE("test_qwen_quantized_kv_cache_is_close_to_exact") {
  const tcapint vocab = 7U, d_model = 32U, d_ff = 32U, heads = 4U;
  QwenDecoderLayerPtr l =
      std::make_shared<QwenDecoderLayer>(d_model, heads, 2U, d_ff, 64U);
  Sequential model({test_embedding(vocab, d_model), l});
  model.eval();
  std::vector<symint> tokens;
  for (int i = 0; i < 60; ++i) {
    tokens.push_back((i * i + 3 * i) % 7);
  }
  l->self_attn->kv_quant_bits = 0;
  const std::vector<real1_f> y =
      to_vector(model.forward(token_tensor(tokens, 0U, 60U)));

  for (int run = 0; run < 2; ++run) {
    model.reset_cache();
    l->self_attn->kv_quant_bits = 8;
    for (size_t t = 0U; t < 60U; t += 20U) {
      const std::vector<real1_f> part =
          to_vector(model.forward(token_tensor(tokens, t, 20U)));
      for (size_t i = 0U; i < 20U; ++i) {
        for (tcapint o = 0U; o < d_model; ++o) {
          REQUIRE(std::abs(part[i + 20U * o] - y[(t + i) + 60U * o]) < 0.05f);
        }
      }
    }
  }
}

TEST_CASE("test_transformer_kv_cache_overflow_throws") {
  const tcapint vocab = 5U, d_model = 4U;
  TransformerEncoderLayerPtr l =
      std::make_shared<TransformerEncoderLayer>(d_model, 1U, 8U, TEST_DTAG);
  Sequential model({test_embedding(vocab, d_model), l});
  model.eval();
  model.set_max_kv_seq_len(3U);
  const std::vector<symint> tokens{1, 2, 3, 4};
  model.forward(token_tensor(tokens, 0U, 3U));
  REQUIRE_THROWS(model.forward(token_tensor(tokens, 3U, 1U)));
  model.reset_cache();
}

TEST_CASE("test_real_matmul_shapes_and_storage") {
  // Row vectors, column vectors, and sparse operands all have to give the
  // same answer as the general case (whichever kernel handles them).
  auto dense = [](const tcapint r, const tcapint c, const double seed) {
    std::vector<real1> v(r * c);
    for (tcapint i = 0U; i < (r * c); ++i) {
      v[i] = (real1)std::sin(seed + 0.9 * (double)i);
    }
    return std::make_shared<Tensor>(v, std::vector<tcapint>{r, c}, false,
                                    TEST_DTAG);
  };
  auto check = [](TensorPtr a, TensorPtr b) {
    const tcapint M = a->shape[0U], K = a->shape[1U], N = b->shape[1U];
    const std::vector<real1_f> av = to_vector(a);
    const std::vector<real1_f> bv = to_vector(b);
    TensorPtr c = a >> b;
    REQUIRE(c->shape == std::vector<tcapint>{M, N});
    const std::vector<real1_f> cv = to_vector(c);
    for (tcapint i = 0U; i < M; ++i) {
      for (tcapint j = 0U; j < N; ++j) {
        real1_f e = 0;
        for (tcapint k = 0U; k < K; ++k) {
          e += av[i + M * k] * bv[k + K * j];
        }
        REQUIRE_FLOAT(cv[i + M * j], e);
      }
    }
  };

  check(dense(3U, 4U, 0.1), dense(4U, 5U, 0.2)); // general
  check(dense(1U, 4U, 0.3), dense(4U, 5U, 0.4)); // single row
  check(dense(3U, 4U, 0.5), dense(4U, 1U, 0.6)); // single column
  check(dense(3U, 1U, 0.7), dense(1U, 5U, 0.8)); // outer product
  check(dense(1U, 4U, 0.9), dense(4U, 1U, 1.0)); // inner product

  // Sparse right-hand operand (as for a zero-initialized Linear weight)
  RealSparseVector sv;
  sv[1U] = R(2);
  sv[7U] = R(-3);
  TensorPtr sparse =
      std::make_shared<Tensor>(sv, std::vector<tcapint>{4U, 2U}, false);
  check(dense(3U, 4U, 1.1), sparse);
}

TEST_CASE("test_axis_sum_3d") {
  // x(i, j, k) = 100 i + 10 j + k
  const tcapint A = 2U, B = 3U, C = 4U;
  std::vector<real1> v(A * B * C);
  for (tcapint i = 0U; i < A; ++i) {
    for (tcapint j = 0U; j < B; ++j) {
      for (tcapint k = 0U; k < C; ++k) {
        v[i + A * (j + B * k)] = R(100 * i + 10 * j + k);
      }
    }
  }
  const tcapint dims[3U] = {A, B, C};
  for (tcapint axis = 0U; axis < 3U; ++axis) {
    TensorPtr x = std::make_shared<Tensor>(v, std::vector<tcapint>{A, B, C},
                                           true, TEST_DTAG);
    TensorPtr y = Tensor::sum(x, axis);
    tcapint rd[3U] = {A, B, C};
    rd[axis] = 1U;
    REQUIRE(y->shape == std::vector<tcapint>{rd[0U], rd[1U], rd[2U]});
    const std::vector<real1_f> yv = to_vector(y);
    for (tcapint i = 0U; i < rd[0U]; ++i) {
      for (tcapint j = 0U; j < rd[1U]; ++j) {
        for (tcapint k = 0U; k < rd[2U]; ++k) {
          real1_f e = 0;
          for (tcapint q = 0U; q < dims[axis]; ++q) {
            e += 100 * ((axis == 0U) ? q : i) + 10 * ((axis == 1U) ? q : j) +
                 ((axis == 2U) ? q : k);
          }
          REQUIRE_FLOAT(yv[i + rd[0U] * (j + rd[1U] * k)], e);
        }
      }
    }

    // d/dx of a weighted sum of y: every x(i, j, k) gets the weight of the
    // element of y that it was summed into.
    std::vector<real1> w(yv.size());
    for (size_t n = 0U; n < w.size(); ++n) {
      w[n] = R(1 + n);
    }
    TensorPtr wt = std::make_shared<Tensor>(w, y->shape, false, TEST_DTAG);
    Tensor::backward(Tensor::sum(y * wt));
    const std::vector<real1_f> g = to_vector(Tensor::detach(x->grad));
    for (tcapint i = 0U; i < A; ++i) {
      for (tcapint j = 0U; j < B; ++j) {
        for (tcapint k = 0U; k < C; ++k) {
          const tcapint yi = (axis == 0U) ? 0U : i;
          const tcapint yj = (axis == 1U) ? 0U : j;
          const tcapint yk = (axis == 2U) ? 0U : k;
          REQUIRE_FLOAT(g[i + A * (j + B * k)],
                        w[yi + rd[0U] * (yj + rd[1U] * yk)]);
        }
      }
    }
  }
}

TEST_CASE("test_view_gradients") {
  const std::vector<real1> v{R(1), R(2), R(3), R(4), R(5), R(6)};
  const std::vector<real1> wv{R(1),    R(10),    R(100),
                              R(1000), R(10000), R(100000)};

  // reshape: same elements, same order
  {
    TensorPtr x = std::make_shared<Tensor>(v, std::vector<tcapint>{2, 3}, true,
                                           TEST_DTAG);
    TensorPtr y = Tensor::reshape(x * R(1), {3, 2});
    Tensor::backward(Tensor::sum(y * y));
    const std::vector<real1_f> g = to_vector(Tensor::detach(x->grad));
    for (size_t i = 0U; i < 6U; ++i) {
      REQUIRE_FLOAT(g[i], 2 * v[i]);
    }
  }

  // transpose: x(i, j) lands at y(j, i)
  {
    TensorPtr x = std::make_shared<Tensor>(v, std::vector<tcapint>{2, 3}, true,
                                           TEST_DTAG);
    TensorPtr y = Tensor::transpose(x * R(1), 0, 1);
    TensorPtr w = std::make_shared<Tensor>(wv, std::vector<tcapint>{3, 2},
                                           false, TEST_DTAG);
    Tensor::backward(Tensor::sum(y * w));
    const std::vector<real1_f> g = to_vector(Tensor::detach(x->grad));
    for (tcapint i = 0U; i < 2U; ++i) {
      for (tcapint j = 0U; j < 3U; ++j) {
        REQUIRE_FLOAT(g[i + 2U * j], wv[j + 3U * i]);
      }
    }
  }

  // batched matmul: L = sum(x @ x^T) over a batch of two 3 x 1... matrices
  {
    TensorPtr x = std::make_shared<Tensor>(v, std::vector<tcapint>{2, 3, 1},
                                           true, TEST_DTAG);
    TensorPtr xs = x * R(1);
    TensorPtr y = xs >> Tensor::transpose(xs, -2, -1); // (2, 3, 3)
    Tensor::backward(Tensor::sum(y));
    // d/dx_b[i] sum_{p,q} x_b[p] x_b[q] = 2 sum_p x_b[p]
    const std::vector<real1_f> g = to_vector(Tensor::detach(x->grad));
    for (tcapint b = 0U; b < 2U; ++b) {
      const real1_f s = v[b] + v[b + 2U] + v[b + 4U];
      for (tcapint i = 0U; i < 3U; ++i) {
        REQUIRE_FLOAT(g[b + 2U * i], 2 * s);
      }
    }
  }
}

TEST_CASE("test_div_denominator_gradient_chain_rule") {
  // L = sum(w * (a / b)), so dL/db = -w * a / b^2
  const std::vector<real1> av{R(1), R(2), R(3)};
  const std::vector<real1> bv{R(2), R(4), R(5)};
  const std::vector<real1> wv{R(3), R(-1), R(10)};
  TensorPtr a =
      std::make_shared<Tensor>(av, std::vector<tcapint>{3}, false, TEST_DTAG);
  TensorPtr b =
      std::make_shared<Tensor>(bv, std::vector<tcapint>{3}, true, TEST_DTAG);
  TensorPtr w =
      std::make_shared<Tensor>(wv, std::vector<tcapint>{3}, false, TEST_DTAG);
  Tensor::backward(Tensor::sum((a / b) * w));
  const std::vector<real1_f> g = to_vector(Tensor::detach(b->grad));
  for (size_t i = 0U; i < 3U; ++i) {
    REQUIRE_FLOAT(g[i], -wv[i] * av[i] / (bv[i] * bv[i]));
  }
}

TEST_CASE("test_sgd_broadcast_bias_update") {
  // The bias is broadcast over 4 sequence positions in the forward pass, but
  // an SGD step must still only apply its (summed) gradient once.
  LinearPtr l =
      std::make_shared<Linear>(2, 3, true, true, DType::REAL, TEST_DTAG);
  l->train();
  TensorPtr x = std::make_shared<Tensor>(
      std::vector<real1>{R(1), R(2), R(3), R(4), R(5), R(6), R(7), R(8)},
      std::vector<tcapint>{1, 4, 2}, false, TEST_DTAG);
  Tensor::backward(Tensor::sum(l->forward(x)));
  // d(sum)/d(bias[o]) = 4 (one per position), and the bias starts at 0.
  sgd_step(l->parameters(), R(0.5));
  l->bias->reset_broadcast();
  const std::vector<real1_f> bias = to_vector(Tensor::detach(l->bias));
  REQUIRE(bias.size() == 3U);
  for (size_t o = 0U; o < 3U; ++o) {
    REQUIRE_FLOAT(bias[o], -2.0f);
  }
}

// The tests below use shapes that the element-wise GPU kernels can't address
// with a single step (or that used to be mistaken for scalars), so they are
// most useful when small tensors are forced onto the device:
//     WEED_GSTRIDE=1 ./unittest --device-gpu

TEST_CASE("test_adam_register_after_forward") {
  // Registering a parameter after a forward pass has broadcast it must still
  // give it one moment (and one update) per stored element.
  LinearPtr l =
      std::make_shared<Linear>(2, 3, true, true, DType::REAL, TEST_DTAG);
  l->train();
  TensorPtr x = std::make_shared<Tensor>(
      std::vector<real1>{R(1), R(2), R(3), R(4), R(5), R(6), R(7), R(8)},
      std::vector<tcapint>{1, 4, 2}, false, TEST_DTAG);
  Adam opt(R(0.5));
  for (size_t i = 1U; i <= 2U; ++i) {
    Tensor::backward(Tensor::sum(l->forward(x)));
    if (i == 1U) {
      opt.register_parameters(l->parameters());
    }
    adam_step(opt, l->parameters());
    zero_grad(l->parameters());
    // The gradient is constant, so each Adam step is just the learning rate.
    l->bias->reset_broadcast();
    REQUIRE(opt.state[l->bias].m->get_broadcast_size() == 3U);
    for (const real1_f &b : to_vector(Tensor::detach(l->bias))) {
      REQUIRE_FLOAT(b, R(-0.5) * R(i));
    }
  }
}

TEST_CASE("test_cross_entropy_large_vocabulary") {
  // This is large enough to use several threads, while the gradient of the
  // product with the (sparse) one-hot targets is written to sparse storage.
  const tcapint T = 32U;
  const tcapint V = 50257U;
  TensorPtr logits =
      std::make_shared<Tensor>(std::vector<real1>(T * V, R(0)),
                               std::vector<tcapint>{1U, T, V}, true, TEST_DTAG);
  std::vector<symint> ids(T);
  for (tcapint i = 0U; i < T; ++i) {
    ids[i] = (symint)((i * 1571U) % V);
  }
  TensorPtr loss = cross_entropy_loss(
      logits, std::make_shared<SymbolTensor>(ids, std::vector<tcapint>{T}));
  REQUIRE_FLOAT(to_vector(Tensor::detach(loss))[0U], std::log((real1_f)V));

  Tensor::backward(loss);
  // d(loss)/d(logit) = (softmax - one_hot) / T
  const std::vector<real1_f> g = to_vector(Tensor::detach(logits->grad));
  REQUIRE(g.size() == (T * V));
  real1_f other = 0;
  for (tcapint i = 0U; i < T; ++i) {
    const tcapint k = i + T * (tcapint)ids[i];
    REQUIRE(std::abs(g[k] * T + 1) < 0.001f);
    other = std::max(other, std::abs(g[k + ((i + 1U < T) ? 1 : -1)]));
  }
  REQUIRE(other < 0.001f);
}

TEST_CASE("test_leading_extent_one_and_broadcast") {
  // (1, 3, 4): a contiguous tensor whose stride[0] is 0
  const tcapint T = 3U, D = 4U;
  std::vector<real1> xv(T * D);
  for (tcapint i = 0U; i < (T * D); ++i) {
    xv[i] = (real1)std::sin(0.3 + 1.37 * (double)i);
  }
  const std::vector<real1> bv{R(10), R(20), R(30), R(40)};

  TensorPtr x = std::make_shared<Tensor>(xv, std::vector<tcapint>{1U, T, D},
                                         false, TEST_DTAG);
  TensorPtr b =
      std::make_shared<Tensor>(bv, std::vector<tcapint>{D}, false, TEST_DTAG);

  const std::vector<real1_f> relu = to_vector(Tensor::relu(x));
  const std::vector<real1_f> tanh = to_vector(Tensor::tanh(x));
  const std::vector<real1_f> sq = to_vector(x * x);
  const std::vector<real1_f> xb = to_vector(x + b);
  const std::vector<real1_f> xg = to_vector(x * b);
  // transposed view: y(0, d, t) = x(0, t, d)
  const std::vector<real1_f> xt = to_vector(Tensor::transpose(x, 1, 2) * R(2));
  for (tcapint t = 0U; t < T; ++t) {
    for (tcapint d = 0U; d < D; ++d) {
      const real1_f v = xv[t + T * d];
      REQUIRE_FLOAT(relu[t + T * d], (v > 0) ? v : 0);
      REQUIRE_FLOAT(tanh[t + T * d], (real1_f)std::tanh(v));
      REQUIRE_FLOAT(sq[t + T * d], v * v);
      REQUIRE_FLOAT(xb[t + T * d], v + bv[d]);
      REQUIRE_FLOAT(xg[t + T * d], v * bv[d]);
      REQUIRE_FLOAT(xt[d + D * t], 2 * v);
    }
  }
}

TEST_CASE("test_softmax_middle_axis") {
  const tcapint A = 2U, B = 3U, C = 4U;
  std::vector<real1> xv(A * B * C);
  for (tcapint i = 0U; i < (A * B * C); ++i) {
    xv[i] = (real1)std::sin(0.9 + 0.71 * (double)i);
  }
  TensorPtr x = std::make_shared<Tensor>(xv, std::vector<tcapint>{A, B, C},
                                         false, TEST_DTAG);
  const std::vector<real1_f> y = to_vector(Tensor::softmax(x, 1));
  const std::vector<real1_f> ly = to_vector(Tensor::logsoftmax(x, 1));
  for (tcapint i = 0U; i < A; ++i) {
    for (tcapint k = 0U; k < C; ++k) {
      real1_f z = 0;
      for (tcapint j = 0U; j < B; ++j) {
        z += (real1_f)std::exp(xv[i + A * (j + B * k)]);
      }
      for (tcapint j = 0U; j < B; ++j) {
        const tcapint n = i + A * (j + B * k);
        REQUIRE_FLOAT(y[n], (real1_f)std::exp(xv[n]) / z);
        REQUIRE_FLOAT(ly[n], xv[n] - (real1_f)std::log(z));
      }
    }
  }
}

TEST_CASE("test_triu_fill_nonsquare") {
  // 2 rows, 5 columns, from the 2nd superdiagonal: element (row, col) is
  // filled if row + 2 <= col.
  const tcapint rows = 2U, cols = 5U;
  TensorPtr m =
      Tensor::zeros({rows, cols}, false, false, DType::REAL, TEST_DTAG);
  Weed::triu_fill(*m, R(-7), 2U);
  const std::vector<real1_f> v = to_vector(m);
  for (tcapint r = 0U; r < rows; ++r) {
    for (tcapint c = 0U; c < cols; ++c) {
      REQUIRE_FLOAT(v[r + rows * c], ((r + 2U) <= c) ? -7.0f : 0.0f);
    }
  }
}

TEST_CASE("test_embedding_repeated_tokens") {
  // Token 1 appears twice, so its row of the gradient gets two contributions.
  const tcapint vocab = 4U, dim = 3U;
  EmbeddingPtr e = test_embedding(vocab, dim);
  e->train();
  const std::vector<symint> ids{1, 0, 3, 1, 2};
  const tcapint N = (tcapint)ids.size();
  SymbolTensorPtr idx = std::make_shared<SymbolTensor>(
      ids, std::vector<tcapint>{1U, N}, false, TEST_DTAG);
  TensorPtr y = e->forward(idx);
  REQUIRE(y->shape == std::vector<tcapint>{1U, N, dim});

  const std::vector<real1_f> w = to_vector(Tensor::detach(e->weight));
  const std::vector<real1_f> yv = to_vector(y);
  for (tcapint n = 0U; n < N; ++n) {
    for (tcapint d = 0U; d < dim; ++d) {
      REQUIRE_FLOAT(yv[n + N * d], w[(tcapint)ids[n] + vocab * d]);
    }
  }

  Tensor::backward(Tensor::sum(y));
  const std::vector<real1_f> g = to_vector(Tensor::detach(e->weight->grad));
  const real1_f count[4U] = {1, 2, 1, 1};
  for (tcapint tok = 0U; tok < vocab; ++tok) {
    for (tcapint d = 0U; d < dim; ++d) {
      REQUIRE_FLOAT(g[tok + vocab * d], count[tok]);
    }
  }
}

TEST_CASE("test_transposed_matmul_values") {
  // Transposed views must give the same product as contiguous operands, for
  // extents of 1 as well.
  for (const tcapint M : {1U, 2U, 5U}) {
    for (const tcapint K : {1U, 3U, 4U}) {
      for (const tcapint N : {1U, 2U, 6U}) {
        std::vector<real1> av(M * K), atv(M * K), bv(K * N), btv(K * N);
        for (tcapint k = 0U; k < K; ++k) {
          for (tcapint i = 0U; i < M; ++i) {
            av[i + k * M] = atv[k + i * K] = real1((real1_f)(i + 2U * k) - 3);
          }
          for (tcapint j = 0U; j < N; ++j) {
            bv[k + j * K] = btv[j + k * N] = real1((real1_f)(3U * k + j) - 2);
          }
        }
        const auto t = [](const std::vector<real1> &v, const tcapint &r,
                          const tcapint &c) {
          return std::make_shared<Tensor>(v, std::vector<tcapint>{r, c}, false,
                                          TEST_DTAG);
        };
        const TensorPtr a[2U]{t(av, M, K), Tensor::transpose(t(atv, K, M))};
        const TensorPtr b[2U]{t(bv, K, N), Tensor::transpose(t(btv, N, K))};
        for (size_t p = 0U; p < 4U; ++p) {
          const std::vector<real1_f> y = to_vector(a[p & 1U] >> b[p >> 1U]);
          REQUIRE(y.size() == (M * N));
          for (tcapint i = 0U; i < M; ++i) {
            for (tcapint j = 0U; j < N; ++j) {
              real1_f e = 0;
              for (tcapint k = 0U; k < K; ++k) {
                e += (real1_f)av[i + k * M] * (real1_f)bv[k + j * K];
              }
              REQUIRE_FLOAT(y[i + j * M], e);
            }
          }
        }
      }
    }
  }
}

TEST_CASE("test_mixed_matmul_values") {
  // (complex 2 x 3) @ (real 3 x 2), and (real 2 x 3) @ (complex 3 x 2)
  const std::vector<complex> cv{complex(R(1), R(2)),   complex(R(0), R(-1)),
                                complex(R(3), R(0)),   complex(R(-2), R(1)),
                                complex(R(0.5), R(0)), complex(R(1), R(1))};
  const std::vector<real1> rv{R(1), R(2), R(3), R(4), R(5), R(6)};
  TensorPtr ca = std::make_shared<Tensor>(cv, std::vector<tcapint>{2, 3}, false,
                                          TEST_DTAG);
  TensorPtr rb = std::make_shared<Tensor>(rv, std::vector<tcapint>{3, 2}, false,
                                          TEST_DTAG);
  TensorPtr ra = std::make_shared<Tensor>(rv, std::vector<tcapint>{2, 3}, false,
                                          TEST_DTAG);
  TensorPtr cb = std::make_shared<Tensor>(cv, std::vector<tcapint>{3, 2}, false,
                                          TEST_DTAG);

  TensorPtr left = (ca >> rb)->cast(DeviceTag::CPU);
  TensorPtr right = (ra >> cb)->cast(DeviceTag::CPU);
  ComplexStorage *ls = static_cast<ComplexStorage *>(left->storage.get());
  ComplexStorage *rs = static_cast<ComplexStorage *>(right->storage.get());
  for (tcapint i = 0U; i < 2U; ++i) {
    for (tcapint j = 0U; j < 2U; ++j) {
      complex el = ZERO_CMPLX, er = ZERO_CMPLX;
      for (tcapint k = 0U; k < 3U; ++k) {
        el += cv[i + 2U * k] * rv[k + 3U * j];
        er += rv[i + 2U * k] * cv[k + 3U * j];
      }
      REQUIRE_CMPLX((*ls)[i + 2U * j], el);
      REQUIRE_CMPLX((*rs)[i + 2U * j], er);
    }
  }
}

TEST_CASE("test_mean_axis_1d") {
  // The mean over the only index of a 1-D tensor, and its gradient
  TensorPtr x =
      std::make_shared<Tensor>(std::vector<real1>{R(1), R(2), R(6)},
                               std::vector<tcapint>{3U}, true, TEST_DTAG);
  TensorPtr y = Tensor::mean(x, 0);
  REQUIRE(y->get_broadcast_size() == 1U);
  REQUIRE_FLOAT(to_vector(y)[0U], R(3));

  Tensor::backward(Tensor::sum(y));
  const std::vector<real1_f> g = to_vector(Tensor::detach(x->grad));
  REQUIRE(g.size() == 3U);
  for (tcapint i = 0U; i < 3U; ++i) {
    REQUIRE_FLOAT(g[i], R(R(1) / R(3)));
  }
}

TEST_CASE("test_mean_axis_extent_one") {
  // The mean over an index of extent 1 must leave its argument's shape alone.
  const std::vector<tcapint> shp{3U, 1U};
  TensorPtr x = std::make_shared<Tensor>(std::vector<real1>{R(1), R(2), R(6)},
                                         shp, true, TEST_DTAG);
  TensorPtr m = Tensor::mean(x, -1);
  REQUIRE(x->shape == shp);
  REQUIRE(m->shape == shp);
  const std::vector<real1_f> mv = to_vector(m);
  REQUIRE_FLOAT(mv[0U], R(1));
  REQUIRE_FLOAT(mv[1U], R(2));
  REQUIRE_FLOAT(mv[2U], R(6));

  // x - mean(x) is identically zero here, so its gradient cancels as well.
  TensorPtr d = x - Tensor::mean(x, -1);
  REQUIRE(x->shape == shp);
  REQUIRE(d->shape == shp);
  for (const real1_f &v : to_vector(d)) {
    REQUIRE_FLOAT(v, R(0));
  }
  Tensor::backward(Tensor::sum(d));
  for (const real1_f &v : to_vector(Tensor::detach(x->grad))) {
    REQUIRE_FLOAT(v, R(0));
  }
}

TEST_CASE("test_seeded_rotation") {
  const size_t d = 64U;
  std::vector<real1> a(2U * d), b(2U * d);
  for (size_t i = 0U; i < a.size(); ++i) {
    a[i] = R(((i * 37U) % 101U) / 50.0 - 1.0);
    b[i] = R(((i * 53U) % 97U) / 48.0 - 1.0);
  }
  auto dot = [](const std::vector<real1> &x, const std::vector<real1> &y) {
    double s = 0.0;
    for (size_t i = 0U; i < x.size(); ++i) {
      s += (double)x[i] * (double)y[i];
    }
    return s;
  };

  for (const RotationType t :
       {NO_ROTATION, UNITARY_ROTATION, HADAMARD_ROTATION, HAAR_ROTATION}) {
    const SeededRotation r(t, 7U, d);
    std::vector<real1> ra = a, rb = b;
    r.apply(ra.data(), ra.size());
    r.apply(rb.data(), rb.size());
    REQUIRE(std::abs(dot(ra, rb) - dot(a, b)) < 1e-3);
    REQUIRE((t == NO_ROTATION) == (std::abs(ra[0U] - a[0U]) < 1e-3));

    // Repeatable from the seed alone, and different for another seed
    std::vector<real1> again = a, other = a;
    SeededRotation(t, 7U, d).apply(again.data(), again.size());
    SeededRotation(t, 8U, d).apply(other.data(), other.size());
    REQUIRE(again == ra);
    REQUIRE((other == ra) == (t == NO_ROTATION));

    r.apply_inverse(ra.data(), ra.size());
    for (size_t i = 0U; i < a.size(); ++i) {
      REQUIRE(std::abs(ra[i] - a[i]) < 1e-4);
    }
  }

  REQUIRE_THROWS(SeededRotation(UNITARY_ROTATION, 7U, 48U));
}

TEST_CASE("test_seeded_rotation_is_portable") {
  // Any compiler (and the Python converter) must get this from the seed.
  std::vector<real1> v{R(1), R(0), R(0), R(0), R(0), R(0), R(0), R(0)};
  SeededRotation(UNITARY_ROTATION, 1U, 8U).apply(v.data(), 8U);
  const std::vector<real1_f> expected{0.3332949f, 0.3727124f,  -0.4977139f,
                                      0.0477586f, -0.3957912f, -0.3055312f,
                                      0.4806060f, -0.1379052f};
  for (size_t i = 0U; i < 8U; ++i) {
    REQUIRE(std::abs(v[i] - expected[i]) < 1e-5);
  }
}

TEST_CASE("test_quantized_linear") {
  // (Not a multiple of the block size)
  const tcapint in = 100U, out = 9U, rows = 5U;
  for (const bool is_bias : {false, true}) {
    Linear l(in, out, is_bias, true, DType::REAL, TEST_DTAG);
    std::vector<real1> xv(rows * in);
    for (size_t i = 0U; i < xv.size(); ++i) {
      xv[i] = R(((i * 37U) % 101U) / 50.0 - 1.0);
    }
    TensorPtr x = std::make_shared<Tensor>(
        xv, std::vector<tcapint>{1U, rows, in}, false, TEST_DTAG);
    l.eval();
    const std::vector<real1_f> y = to_vector(l.forward(x));
    double norm = 0.0;
    for (const real1_f &v : y) {
      norm += v * v;
    }

    for (const int bits : {4, 8}) {
      for (const RotationType t :
           {NO_ROTATION, UNITARY_ROTATION, HADAMARD_ROTATION, HAAR_ROTATION}) {
        QuantizedLinear q(l, bits, 3U, t);
        const TensorPtr yq = q.forward(x);
        REQUIRE(yq->shape == std::vector<tcapint>{1U, rows, out});
        const std::vector<real1_f> yv = to_vector(yq);
        double err = 0.0;
        for (size_t i = 0U; i < y.size(); ++i) {
          err += (yv[i] - y[i]) * (yv[i] - y[i]);
        }
        REQUIRE(std::sqrt(err / norm) < ((bits == 4) ? 0.25 : 0.025));

        // Through a file
        std::stringstream ss;
        q.save(ss);
        const ModulePtr m = Module::load(ss);
        REQUIRE(m->mtype == QUANTIZED_LINEAR_T);
        REQUIRE(m->parameters().size() == (is_bias ? 1U : 0U));
        REQUIRE(to_vector(m->forward(x)) == yv);
      }
    }
    REQUIRE_THROWS(QuantizedLinear(l, 5));
  }
}

TEST_CASE("test_convert_weights") {
  const tcapint vocab = 7U, d_model = 32U, heads = 4U, seq = 6U;
  std::vector<symint> tokens;
  for (tcapint i = 0U; i < seq; ++i) {
    tokens.push_back((symint)((i * i + 3U * i) % vocab));
  }
  auto run = [&](const ModulePtr &m) {
    m->reset_cache();
    m->eval();
    return to_vector(m->forward(token_tensor(tokens, 0U, seq)));
  };
  auto error = [](const std::vector<real1_f> &a,
                  const std::vector<real1_f> &b) {
    REQUIRE(a.size() == b.size());
    double e = 0.0, n = 0.0;
    for (size_t i = 0U; i < a.size(); ++i) {
      e += (a[i] - b[i]) * (a[i] - b[i]);
      n += b[i] * b[i];
    }
    return std::sqrt(e / n);
  };
  auto bytes = [](const ModulePtr &m) {
    std::stringstream ss;
    m->save(ss);
    return ss.str();
  };

  for (const bool is_qwen : {false, true}) {
    ModulePtr layer;
    if (is_qwen) {
      layer = std::make_shared<QwenDecoderLayer>(d_model, heads, 2U, 48U, 64U);
    } else {
      layer = std::make_shared<TransformerEncoderLayer>(d_model, heads, 48U,
                                                        TEST_DTAG);
    }
    // (The last layer has nothing around it but the Sequential.)
    ModulePtr m = std::make_shared<Sequential>(std::vector<ModulePtr>{
        test_embedding(vocab, d_model), layer,
        std::make_shared<Linear>(d_model, vocab, true, true, DType::REAL,
                                 TEST_DTAG)});
    const tcapint matrices = is_qwen ? 8U : 7U;
    const size_t params = m->parameters().size();
    const std::vector<real1_f> y = run(m);

    // Nothing to restore
    WeightFormat full(0);
    REQUIRE(Module::convert_weights(m, full) == m);
    REQUIRE(full.converted == 0U);

    WeightFormat q8(8, UNITARY_ROTATION, 11U);
    m = Module::convert_weights(m, q8);
    REQUIRE(q8.converted == matrices);
    REQUIRE(q8.seed == 11U + matrices);
    REQUIRE(m->parameters().size() == params - matrices);
    const std::vector<real1_f> yq = run(m);
    REQUIRE(error(yq, y) < 0.05);

    // The same format again is not rounded again.
    const std::string file = bytes(m);
    WeightFormat same(8, UNITARY_ROTATION, 11U);
    m = Module::convert_weights(m, same);
    REQUIRE(same.converted == 0U);
    REQUIRE(bytes(m) == file);

    // Another format
    WeightFormat h8(8, HADAMARD_ROTATION, 11U);
    m = Module::convert_weights(m, h8);
    REQUIRE(h8.converted == matrices);
    REQUIRE(error(run(m), yq) < 0.05);

    // Back to full precision, without any further loss, through a file
    std::stringstream ss(file);
    m = Module::load(ss);
    m = Module::convert_weights(m, full);
    REQUIRE(full.converted == matrices);
    std::stringstream restored(bytes(m));
    m = Module::load(restored);
    REQUIRE(error(run(m), yq) < 1e-4);
    REQUIRE(m->parameters().size() == params);

    // Now it can be trained, and every weight takes part.
    std::vector<std::vector<real1_f>> before;
    for (const ParameterPtr &p : m->parameters()) {
      before.push_back(to_vector(p));
    }
    m->train();
    const SymbolTensorPtr targets = std::make_shared<SymbolTensor>(
        std::vector<symint>(tokens.rbegin(), tokens.rend()),
        std::vector<tcapint>{seq});
    Tensor::backward(
        cross_entropy_loss(m->forward(token_tensor(tokens, 0U, seq)), targets));
    sgd_step(m->parameters(), R(0.5));
    m->eval();
    const std::vector<ParameterPtr> after = m->parameters();
    for (size_t i = 0U; i < after.size(); ++i) {
      REQUIRE(to_vector(after[i]) != before[i]);
    }

    // The tuned model can be quantized, too.
    const std::vector<real1_f> yt = run(m);
    WeightFormat again(8, UNITARY_ROTATION, 12U);
    m = Module::convert_weights(m, again);
    REQUIRE(again.converted == matrices);
    REQUIRE(error(run(m), yt) < 0.05);
  }

  // A layer on its own, with more than one block, and a remainder
  const ModulePtr l =
      std::make_shared<Linear>(100U, 9U, true, true, DType::REAL, TEST_DTAG);
  for (const int bits : {4, 8}) {
    WeightFormat f(bits), full(0);
    const ModulePtr q = Module::convert_weights(l, f);
    REQUIRE(q->mtype == QUANTIZED_LINEAR_T);
    REQUIRE(l->mtype == LINEAR_T);
    const ModulePtr d = Module::convert_weights(q, full);
    REQUIRE(d->mtype == LINEAR_T);
    d->eval();
    std::vector<real1> xv(300U);
    for (size_t i = 0U; i < xv.size(); ++i) {
      xv[i] = R(((i * 37U) % 101U) / 50.0 - 1.0);
    }
    const TensorPtr x = std::make_shared<Tensor>(
        xv, std::vector<tcapint>{1U, 3U, 100U}, false, TEST_DTAG);
    REQUIRE(error(to_vector(d->forward(x)), to_vector(q->forward(x))) < 1e-4);
  }

  REQUIRE_THROWS(WeightFormat(5));
  REQUIRE_THROWS(WeightFormat(8, (RotationType)4));
}

TEST_CASE("test_convert_weights_recurrent") {
  for (const bool is_lstm : {false, true}) {
    ModulePtr m;
    if (is_lstm) {
      m = std::make_shared<LSTM>(6U, 5U, TEST_DTAG);
    } else {
      m = std::make_shared<GRU>(6U, 5U, TEST_DTAG);
    }
    std::vector<std::vector<real1_f>> before;
    for (const ParameterPtr &p : m->parameters()) {
      before.push_back(to_vector(p));
    }
    WeightFormat q8(8), full(0);
    m = Module::convert_weights(m, q8);
    REQUIRE(q8.converted == 2U);
    REQUIRE(m->parameters().size() == 2U);
    m = Module::convert_weights(m, full);
    REQUIRE(full.converted == 2U);
    const std::vector<ParameterPtr> after = m->parameters();
    REQUIRE(after.size() == before.size());
    for (size_t i = 0U; i < after.size(); ++i) {
      const std::vector<real1_f> v = to_vector(after[i]);
      REQUIRE(v.size() == before[i].size());
      for (size_t j = 0U; j < v.size(); ++j) {
        REQUIRE(std::abs(v[j] - before[i][j]) < 0.02f);
      }
    }
  }
}

TEST_CASE("test_mixture_of_experts") {
  const tcapint d = 6U, count = 5U, k = 2U, rows = 7U;
  MixtureOfExperts m(d, 8U, count, k);
  m.eval();
  std::vector<real1> xv(rows * d);
  for (size_t i = 0U; i < xv.size(); ++i) {
    xv[i] = R(((i * 37U) % 101U) / 25.0 - 2.0);
  }
  const TensorPtr x = std::make_shared<Tensor>(
      xv, std::vector<tcapint>{1U, rows, d}, false, TEST_DTAG);
  const TensorPtr yt = m.forward(x);
  REQUIRE(yt->shape == x->shape);
  const std::vector<real1_f> y = to_vector(yt);

  // Against every expert's output for every row
  const std::vector<real1_f> l = to_vector(m.router->forward(x));
  std::vector<std::vector<real1_f>> ey;
  for (const SwiGLUPtr &e : m.experts) {
    ey.push_back(to_vector(e->forward(x)));
  }
  for (tcapint r = 0U; r < rows; ++r) {
    std::vector<std::pair<real1_f, tcapint>> best;
    for (tcapint e = 0U; e < count; ++e) {
      best.emplace_back(-l[r + e * rows], e);
    }
    std::sort(best.begin(), best.end());
    const double a = std::exp(-best[0U].first), b = std::exp(-best[1U].first);
    for (tcapint j = 0U; j < d; ++j) {
      const double expected = (a * ey[best[0U].second][r + j * rows] +
                               b * ey[best[1U].second][r + j * rows]) /
                              (a + b);
      REQUIRE(std::abs(y[r + j * rows] - expected) < 1e-4);
    }
  }

  // Through a file, and quantized (except for the router)
  std::stringstream ss;
  m.save(ss);
  const ModulePtr n = Module::load(ss);
  n->eval();
  REQUIRE(to_vector(n->forward(x)) == y);
  WeightFormat f(8, UNITARY_ROTATION, 3U);
  n->convert_weights(f);
  REQUIRE(f.converted == (3U * count));
  const std::vector<real1_f> q = to_vector(n->forward(x));
  for (size_t i = 0U; i < y.size(); ++i) {
    REQUIRE(std::abs(q[i] - y[i]) < 0.1);
  }

  REQUIRE_THROWS(MixtureOfExperts(d, 8U, count, count + 1U));
}

TEST_CASE("test_quantized_cache_attention") {
  // The separate path for a quantized KV cache has the same outputs as general
  // attention, with every option at once.
  const tcapint B = 2U, T = 9U, d = 32U, heads = 4U, kv_heads = 2U, hd = 16U;
  MultiHeadAttention m(d, heads, kv_heads, hd, TEST_DTAG,
                       std::make_shared<RoPE>(hd, 64U, 10000.0f, 8U), 0.0f, -1,
                       true, 8);
  RMSNormPtr q_norm = std::make_shared<RMSNorm>(hd);
  RMSNormPtr k_norm = std::make_shared<RMSNorm>(hd);
  m.set_qk_norm(q_norm, k_norm);
  m.set_output_gate(std::make_shared<Linear>(d, heads * hd, false));
  m.eval();

  std::vector<real1> xv(B * T * d);
  for (size_t i = 0U; i < xv.size(); ++i) {
    xv[i] = R(((i * 37U) % 101U) / 25.0 - 2.0);
  }
  const TensorPtr x = std::make_shared<Tensor>(
      xv, std::vector<tcapint>{B, T, d}, false, TEST_DTAG);

  m.use_kv_cache = false;
  // (Without a cache, nothing masks later tokens but the causal mask.)
  const std::vector<real1_f> y = to_vector(m.forward(x));
  m.use_kv_cache = true;
  for (const std::vector<tcapint> &parts :
       {std::vector<tcapint>{T}, std::vector<tcapint>{4U, 1U, 1U, 3U}}) {
    m.reset_cache();
    tcapint begin = 0U;
    for (const tcapint &count : parts) {
      const TensorPtr part =
          Tensor::contiguous(Tensor::slice(x, 1, begin, count));
      const std::vector<real1_f> p = to_vector(m.forward(part));
      for (tcapint j = 0U; j < d; ++j) {
        for (tcapint t = 0U; t < count; ++t) {
          for (tcapint b = 0U; b < B; ++b) {
            REQUIRE(std::abs(p[b + B * (t + count * j)] -
                             y[b + B * (begin + t + T * j)]) < 1e-4);
          }
        }
      }
      begin += count;
    }
    REQUIRE(m.get_kv_cache_len() == T);
  }
}

TEST_CASE("test_linear_forward_many") {
  const tcapint d = 70U, rows = 3U;
  std::vector<real1> xv(rows * d);
  for (size_t i = 0U; i < xv.size(); ++i) {
    xv[i] = R(((i * 37U) % 101U) / 25.0 - 2.0);
  }
  const TensorPtr x = std::make_shared<Tensor>(
      xv, std::vector<tcapint>{1U, rows, d}, false, TEST_DTAG);
  // Different output sizes, bits and seeds, and one that isn't quantized
  Linear a(d, 40U), b(d, 90U, false);
  std::vector<LinearPtr> l{std::make_shared<QuantizedLinear>(a, 8, 1U),
                           std::make_shared<QuantizedLinear>(b, 4, 2U),
                           std::make_shared<QuantizedLinear>(b, 8, 3U)};
  for (int i = 0; i < 2; ++i) {
    for (const LinearPtr &m : l) {
      m->eval();
    }
    const std::vector<TensorPtr> y = Linear::forward_many(x, l);
    REQUIRE(y.size() == l.size());
    for (size_t j = 0U; j < l.size(); ++j) {
      REQUIRE(y[j]->shape ==
              std::vector<tcapint>{1U, rows, l[j]->out_features});
      REQUIRE(to_vector(y[j]) == to_vector(l[j]->forward(x)));
    }
    l.push_back(std::make_shared<Linear>(d, 20U));
  }
}

TEST_CASE("test_gated_delta_net") {
  const tcapint d = 6U, kh = 2U, vh = 4U, kd = 3U, vd = 5U, rows = 9U;
  GatedDeltaNet m(d, kh, vh, kd, vd);
  // A convolution that isn't trivial
  std::vector<real1> cv(m.conv->get_size());
  for (size_t i = 0U; i < cv.size(); ++i) {
    cv[i] = R(((i * 29U) % 31U) / 15.0 - 1.0);
  }
  m.conv = std::make_shared<Parameter>(cv, m.conv->shape);
  m.eval();
  std::vector<real1> xv(rows * d);
  for (size_t i = 0U; i < xv.size(); ++i) {
    xv[i] = R(((i * 37U) % 101U) / 25.0 - 2.0);
  }
  auto slice = [&](const tcapint &begin, const tcapint &count) {
    std::vector<real1> v(count * d);
    for (tcapint j = 0U; j < d; ++j) {
      for (tcapint t = 0U; t < count; ++t) {
        v[t + j * count] = xv[begin + t + j * rows];
      }
    }
    return std::make_shared<Tensor>(v, std::vector<tcapint>{1U, count, d},
                                    false, TEST_DTAG);
  };

  const TensorPtr yt = m.forward(slice(0U, rows));
  REQUIRE(yt->shape == std::vector<tcapint>{1U, rows, d});
  REQUIRE(m.get_kv_cache_len() == rows);
  const std::vector<real1_f> y = to_vector(yt);

  // Any split of the tokens gives the same outputs.
  for (const std::vector<tcapint> &parts :
       {std::vector<tcapint>(rows, 1U), std::vector<tcapint>{2U, 5U, 2U}}) {
    m.reset_cache();
    tcapint begin = 0U;
    for (const tcapint &count : parts) {
      const std::vector<real1_f> p = to_vector(m.forward(slice(begin, count)));
      for (tcapint t = 0U; t < count; ++t) {
        for (tcapint j = 0U; j < d; ++j) {
          REQUIRE(std::abs(p[t + j * count] - y[begin + t + j * rows]) < 1e-4);
        }
      }
      begin += count;
    }
  }

  // Through a file, and quantized (except for the two small projections)
  std::stringstream ss;
  m.save(ss);
  const ModulePtr n = Module::load(ss);
  n->eval();
  REQUIRE(to_vector(n->forward(slice(0U, rows))) == y);
  WeightFormat f(8, UNITARY_ROTATION, 3U);
  n->convert_weights(f);
  REQUIRE(f.converted == 3U);

  REQUIRE_THROWS(GatedDeltaNet(d, 3U, 4U, kd, vd));
}

// Any split of the tokens gives the same outputs as all of them at once.
static void check_splits(Module &m, const std::vector<symint> &ids,
                         const std::vector<real1> &xv, const tcapint &B,
                         const tcapint &T, const tcapint &d) {
  const auto run = [&](const tcapint &begin, const tcapint &count) {
    std::vector<real1> v(B * count * d);
    std::vector<symint> i(B * count);
    for (tcapint t = 0U; t < count; ++t) {
      for (tcapint b = 0U; b < B; ++b) {
        i[b + B * t] = ids[b + B * (begin + t)];
        for (tcapint j = 0U; j < d; ++j) {
          v[b + B * (t + count * j)] = xv[b + B * (begin + t + T * j)];
        }
      }
    }
    m.set_token_ids(std::make_shared<SymbolTensor>(
        i, std::vector<tcapint>{B, count}, TEST_DTAG));
    return to_vector(m.forward(std::make_shared<Tensor>(
        v, std::vector<tcapint>{B, count, d}, false, TEST_DTAG)));
  };
  m.reset_cache();
  const std::vector<real1_f> y = run(0U, T);
  const tcapint features = y.size() / (B * T);
  for (const std::vector<tcapint> &parts :
       {std::vector<tcapint>(T, 1U), std::vector<tcapint>{3U, 1U, T - 4U}}) {
    m.reset_cache();
    tcapint begin = 0U;
    for (const tcapint &count : parts) {
      const std::vector<real1_f> p = run(begin, count);
      for (tcapint j = 0U; j < features; ++j) {
        for (tcapint t = 0U; t < count; ++t) {
          for (tcapint b = 0U; b < B; ++b) {
            REQUIRE(std::abs(p[b + B * (t + count * j)] -
                             y[b + B * (begin + t + T * j)]) < 1e-4);
          }
        }
      }
      begin += count;
    }
  }
  m.reset_cache();
}

static std::vector<real1> some_values(const size_t &n, const size_t &step) {
  std::vector<real1> v(n);
  for (size_t i = 0U; i < n; ++i) {
    v[i] = R(((i * step) % 101U) / 25.0 - 2.0);
  }

  return v;
}

static NgramLayerPtr make_ngram_layer(const tcapint &d,
                                      const tcapint &streams) {
  const tcapint width = streams * d;
  NgramLayerPtr m = std::make_shared<NgramLayer>();
  m->d_model = d;
  m->streams = streams;
  m->ngram_size = 3U;
  m->heads_per_ngram = 2U;
  m->separator = 7;
  m->conv_size = 2U;
  m->eps = 1e-6f;
  // (Large enough to overflow)
  m->multipliers = {4611686018427387905, 3074457345618258603,
                    6148914691236517205};
  m->sizes = {11, 13, 17, 19};
  m->offsets = {0, 11, 24, 41};
  m->table = std::make_shared<RowTable>(5U, some_values(60U * 5U, 37U));
  m->W_key = std::make_shared<Linear>(20U, width, false);
  m->W_value = std::make_shared<Linear>(20U, d, false);
  const std::vector<real1> ones(width, ONE_R1);
  m->norm_key = std::make_shared<Parameter>(ones, std::vector<tcapint>{width});
  m->norm_query =
      std::make_shared<Parameter>(ones, std::vector<tcapint>{width});
  m->norm_conv = std::make_shared<Parameter>(ones, std::vector<tcapint>{width});
  m->conv = std::make_shared<Parameter>(some_values(2U * width, 29U),
                                        std::vector<tcapint>{2U, width});
  m->check();
  m->eval();

  return m;
}

TEST_CASE("test_ngram_hash") {
  const NgramLayerPtr m = make_ngram_layer(4U, 2U);
  // The rows for a sequence with a separator (7) in the middle
  const std::vector<symint> ids{3, 5, 7, 5, 3, 3};
  const std::vector<tcapint> all = m->hash(ids, 1U, 6U);
  REQUIRE(all.size() == 24U);
  // From arithmetic with wide integers, in Python
  REQUIRE(std::vector<tcapint>(all.begin(), all.begin() + 12U) ==
          std::vector<tcapint>{2U, 13U, 25U, 48U, 0U, 11U, 38U, 53U, 7U, 20U,
                               24U, 55U});
  // Tokens after a separator don't depend on what came before it.
  m->reset_cache();
  const std::vector<tcapint> tail =
      m->hash(std::vector<symint>{5, 3, 3}, 1U, 3U);
  REQUIRE(tail == std::vector<tcapint>(all.begin() + 12U, all.end()));
  // The last tokens are kept between calls.
  m->reset_cache();
  std::vector<tcapint> steps;
  for (const symint &i : ids) {
    const std::vector<tcapint> r = m->hash(std::vector<symint>{i}, 1U, 1U);
    steps.insert(steps.end(), r.begin(), r.end());
  }
  REQUIRE(steps == all);
}

TEST_CASE("test_row_table") {
  const tcapint dim = 3U, rows = 4U;
  const std::vector<real1> v = some_values(rows * dim, 37U);
  // In front of a table with 8 bits, and one with 16
  std::stringstream ss;
  RowTable(dim, v).save(ss);
  const auto put = [&ss](const void *p, const size_t &n) {
    ss.write(reinterpret_cast<const char *>(p), (std::streamsize)n);
  };
  const tcapint two = 2U;
  for (const symint bits : {8, 16}) {
    put(&two, sizeof(two));
    put(&dim, sizeof(dim));
    put(&bits, sizeof(bits));
    for (int r = 0; r < 2; ++r) {
      if (bits == 8) {
        const float scale = 0.5f + r;
        const int8_t c[3U] = {-4, 0, 6};
        put(&scale, sizeof(scale));
        put(c, sizeof(c));
      } else {
        const uint16_t c[3U] = {0x3f80U, 0xc000U, (uint16_t)(0x4040U + r)};
        put(c, sizeof(c));
      }
    }
  }
  const std::string path = "weed_test_row_table.bin";
  {
    std::ofstream o(path, std::ios::out | std::ios::binary);
    o << ss.str();
  }

  for (const bool is_file : {false, true}) {
    std::ifstream f(path, std::ios::in | std::ios::binary);
    std::unique_ptr<RowTable::FileScope> scope;
    if (is_file) {
      scope.reset(new RowTable::FileScope(path));
    }
    std::istream &is = is_file ? (std::istream &)f : (std::istream &)ss;
    const RowTablePtr t = RowTable::load(is);
    const std::vector<real1> r = t->read({3U, 0U, 3U});
    for (tcapint j = 0U; j < dim; ++j) {
      REQUIRE(r[j] == v[3U * dim + j]);
      REQUIRE(r[dim + j] == v[j]);
      REQUIRE(r[2U * dim + j] == v[3U * dim + j]);
    }
    REQUIRE_THROWS(t->read({rows}));
    REQUIRE(RowTable::load(is)->read({1U}) ==
            std::vector<real1>{R(-6.0), R(0.0), R(9.0)});
    REQUIRE(RowTable::load(is)->read({1U}) ==
            std::vector<real1>{R(1.0), R(-2.0), R(3.015625)});
    // Copy from the file
    std::stringstream copy;
    t->save(copy);
    REQUIRE(RowTable::load(copy.seekg(0)));
  }
  std::remove(path.c_str());
}

TEST_CASE("test_token_indexer") {
  const tcapint B = 2U, T = 11U, d = 6U, heads = 2U, hd = 8U;
  const tcapint budget = 4U, group = 2U;
  const RoPE rope(16U, 64U, 10000.0f, 4U);
  TokenIndexer m(d, heads, hd, budget, group);
  const tcapint width = (heads + 1U) * hd;
  const std::vector<real1> v = some_values(B * T * width, 37U);
  const TensorPtr all =
      std::make_shared<Tensor>(v, std::vector<tcapint>{B, T, width});
  const std::vector<uint8_t> f = m.select(all, rope, B, T);
  REQUIRE(f.size() == (B * T * T));
  for (tcapint b = 0U; b < B; ++b) {
    for (tcapint t = 0U; t < T; ++t) {
      const uint8_t *row = f.data() + T * (t + T * b);
      const tcapint complete = ((t + 1U) / group) * group;
      // At most the budget, in whole groups, and then everything after the last
      // complete group
      tcapint count = 0U;
      for (tcapint p = 0U; p < complete; ++p) {
        count += row[p];
        REQUIRE(row[p] == row[p - (p % group)]);
      }
      REQUIRE(count == std::min(budget, complete));
      for (tcapint p = complete; p < T; ++p) {
        REQUIRE(row[p] == ((p <= t) ? 1U : 0U));
      }
    }
  }

  // One token at a time
  m.reset();
  for (tcapint t = 0U; t < T; ++t) {
    const std::vector<uint8_t> s =
        m.select(Tensor::contiguous(Tensor::slice(all, 1, t, 1U)), rope, B, 1U);
    // (Up to the budget, there is nothing to choose.)
    REQUIRE(s.empty() == (((t + 1U) / group) <= (budget / group)));
    for (tcapint b = 0U; !s.empty() && (b < B); ++b) {
      for (tcapint p = 0U; p <= t; ++p) {
        REQUIRE(s[p + (t + 1U) * b] == f[p + T * (t + T * b)]);
      }
    }
  }

  REQUIRE_THROWS(TokenIndexer(d, heads, hd, 5U, group));
}

TEST_CASE("test_indexed_attention") {
  const tcapint B = 2U, T = 12U, d = 32U, heads = 4U, hd = 16U;
  MultiHeadAttention m(d, heads, 2U, hd, TEST_DTAG,
                       std::make_shared<RoPE>(hd, 64U, 10000.0f, 8U), 0.0f, -1,
                       true, 0);
  m.set_qk_norm(std::make_shared<RMSNorm>(hd), std::make_shared<RMSNorm>(hd));
  REQUIRE_THROWS(
      m.set_indexer(std::make_shared<TokenIndexer>(d, 2U, 12U, 4U, 2U)));
  m.set_output_gate(std::make_shared<Linear>(d, heads * hd, false));
  m.eval();
  const std::vector<real1> xv = some_values(B * T * d, 37U);
  const TensorPtr x = std::make_shared<Tensor>(
      xv, std::vector<tcapint>{B, T, d}, false, TEST_DTAG);
  const std::vector<real1_f> dense = to_vector(m.forward(x));
  m.reset_cache();
  const auto distance = [](const std::vector<real1_f> &a,
                           const std::vector<real1_f> &b) {
    real1_f e = 0.0f;
    for (size_t i = 0U; i < a.size(); ++i) {
      e = std::max(e, std::abs(a[i] - b[i]));
    }
    return e;
  };

  // With a large budget, it changes nothing.
  m.set_indexer(std::make_shared<TokenIndexer>(d, 2U, 12U, 12U, 2U));
  m.eval();
  REQUIRE(m.mtype == MULTIHEAD_ATTENTION_INDEXED_T);
  REQUIRE(distance(to_vector(m.forward(x)), dense) < 1e-5);
  m.reset_cache();

  m.set_indexer(std::make_shared<TokenIndexer>(d, 2U, 12U, 4U, 2U));
  m.eval();
  const std::vector<real1_f> y = to_vector(m.forward(x));
  REQUIRE(distance(y, dense) > 1e-3);
  const std::vector<symint> ids(B * T, 0);
  // With an exact KV cache, and with a quantized one (which is still exact for
  // this few tokens), and then without any
  check_splits(m, ids, xv, B, T, d);
  m.kv_quant_bits = 8;
  REQUIRE(distance(to_vector(m.forward(x)), y) < 1e-4);
  check_splits(m, ids, xv, B, T, d);
  std::stringstream ss;
  m.save(ss);
  const ModulePtr n = Module::load(ss);
  n->eval();
  REQUIRE(distance(to_vector(n->forward(x)), y) < 1e-4);
  m.use_kv_cache = false;
  REQUIRE(distance(to_vector(m.forward(x)), y) < 1e-4);
  REQUIRE(distance(to_vector(m.forward(x)), y) < 1e-4);
}

TEST_CASE("test_hyper_decoder_layer") {
  const tcapint B = 2U, T = 9U, d = 12U, streams = 3U, rank = 5U;
  HyperDecoderLayer m(std::make_shared<HyperConnection>(d, streams, rank),
                      std::make_shared<GatedDeltaNet>(d, 2U, 4U, 3U, 5U),
                      std::make_shared<HyperConnection>(d, streams, rank),
                      std::make_shared<SwiGLU>(d, 20U),
                      make_ngram_layer(d, streams));
  static_cast<GatedDeltaNet *>(m.mixer.get())->set_sigmoid_gate(true);
  m.eval();
  const std::vector<real1> xv = some_values(B * T * d, 37U);
  std::vector<symint> ids(B * T);
  for (size_t i = 0U; i < ids.size(); ++i) {
    ids[i] = (symint)((i * 5U) % 9U);
  }
  check_splits(m, ids, xv, B, T, d);

  const TensorPtr x = std::make_shared<Tensor>(
      xv, std::vector<tcapint>{B, T, d}, false, TEST_DTAG);
  const SymbolTensorPtr i = std::make_shared<SymbolTensor>(
      ids, std::vector<tcapint>{B, T}, TEST_DTAG);
  m.set_token_ids(i);
  const TensorPtr yt = m.forward(x);
  REQUIRE(yt->shape == std::vector<tcapint>{B, T, streams * d});
  const std::vector<real1_f> y = to_vector(yt);
  // The ids are needed for every call.
  REQUIRE_THROWS(m.forward(x));

  // The first layer copies its input to every stream.
  std::vector<real1> copies;
  for (tcapint s = 0U; s < streams; ++s) {
    copies.insert(copies.end(), xv.begin(), xv.end());
  }
  m.reset_cache();
  m.set_token_ids(i);
  REQUIRE(to_vector(m.forward(std::make_shared<Tensor>(
              copies, std::vector<tcapint>{B, T, streams * d}, false,
              TEST_DTAG))) == y);

  // Through a file, which can be replaced while its table is in use
  const std::string path = "weed_test_hyper.weed";
  m.save_file(path);
  ModulePtr n = Module::load_file(path);
#if !defined(_WIN32)
  n->save_file(path);
  n = Module::load_file(path);
#endif
  n->eval();
  n->set_token_ids(i);
  REQUIRE(to_vector(n->forward(x)) == y);
  n->reset_cache();
  WeightFormat f(8, UNITARY_ROTATION, 3U);
  n->convert_weights(f);
  // Two for the table's features, two for each connection, three for the
  // GatedDeltaNet, and three for the SwiGLU
  REQUIRE(f.converted == 12U);
  n->set_token_ids(i);
  const std::vector<real1_f> q = to_vector(n->forward(x));
  real1_f error = 0.0f, size = 0.0f;
  for (size_t k = 0U; k < y.size(); ++k) {
    error += (q[k] - y[k]) * (q[k] - y[k]);
    size += y[k] * y[k];
  }
  REQUIRE(std::sqrt(error / size) < 0.03);
  n = nullptr;
  std::remove(path.c_str());

  // The end of a model
  HyperConnection last(d, streams, rank, false);
  last.eval();
  REQUIRE(last.forward(yt)->shape == std::vector<tcapint>{B, T, d});
  REQUIRE_THROWS(last.forward(x));
}

// The same (uniform) random values on every platform
static std::vector<real1> random_values(const size_t &n, const unsigned &seed,
                                        const real1_f &scale = 1.0f) {
  std::mt19937 gen(seed);
  std::vector<real1> v(n);
  for (real1 &e : v) {
    e = R(scale * ((real1_f)(gen() >> 8U) / (1U << 23U) - 1.0f));
  }

  return v;
}

// Compare the gradients of a (random) weighted sum of the outputs with finite
// differences, in one direction of each parameter and of the input. The
// parameters are replaced with random ones around their values. ("seed" must be
// one for which no expert is on the verge of being picked.)
// Returns how many parameters have no gradient.
static size_t check_gradients(Module &m, const std::vector<real1> &xv,
                              const std::vector<tcapint> &shape,
                              const std::vector<symint> &ids,
                              const unsigned &seed = 1U) {
  const double step = 6e-4, tol = 2e-2;

  std::vector<real1> weights;
  const auto forward = [&](const std::vector<real1> &v, const bool &rg) {
    if (!ids.empty()) {
      m.set_token_ids(std::make_shared<SymbolTensor>(
          ids, std::vector<tcapint>{shape[0U], shape[1U]}, TEST_DTAG));
    }
    return m.forward(std::make_shared<Tensor>(v, shape, rg, TEST_DTAG));
  };
  const auto loss_at = [&](const std::vector<real1> &v) {
    m.eval();
    m.reset_cache();
    const std::vector<real1_f> y = to_vector(forward(v, false));
    m.reset_cache();
    double sum = 0.0;
    for (size_t i = 0U; i < y.size(); ++i) {
      sum += (double)y[i] * (double)weights[i];
    }
    return sum;
  };
  // Along the gradient, plus as far in a random direction
  const auto get_direction = [&](const std::vector<real1_f> &g) {
    std::vector<real1> v = random_values(g.size(), seed + 1U);
    double a = 1e-30, b = 0.0;
    for (size_t i = 0U; i < g.size(); ++i) {
      a += (double)g[i] * (double)g[i];
      b += (double)v[i] * (double)v[i];
    }
    for (size_t i = 0U; i < g.size(); ++i) {
      v[i] = R((double)g[i] / std::sqrt(a) + (double)v[i] / std::sqrt(b));
    }
    return v;
  };
  const auto check = [&](const std::vector<real1_f> &g,
                         const std::vector<real1> &direction,
                         const double &expected) {
    double found = 0.0, size = 0.0;
    for (size_t i = 0U; i < g.size(); ++i) {
      found += (double)g[i] * (double)direction[i];
      size += (double)g[i] * (double)g[i];
    }
    INFO("finite difference " << expected << ", gradient " << found);
    REQUIRE(std::abs(expected - found) <= (tol * std::sqrt(size) + 1e-3));
  };

  unsigned s = seed + 2U;
  for (const ParameterPtr &p : m.parameters()) {
    const std::vector<real1_f> old = to_vector(Tensor::detach(p));
    const bool is_matrix = p->shape.size() > 1U;
    std::vector<real1> v =
        random_values(old.size(), s++, is_matrix ? 0.6f : 0.2f);
    for (size_t i = 0U; !is_matrix && (i < v.size()); ++i) {
      v[i] += R(old[i]);
    }
    p->storage = std::make_shared<Tensor>(v, std::vector<tcapint>{v.size()},
                                          false, TEST_DTAG)
                     ->storage;
  }

  m.train();
  if (!ids.empty()) {
    m.set_token_ids(std::make_shared<SymbolTensor>(
        ids, std::vector<tcapint>{shape[0U], shape[1U]}, TEST_DTAG));
  }
  const TensorPtr x = std::make_shared<Tensor>(xv, shape, true, TEST_DTAG);
  TensorPtr y = m.forward(x);
  weights = random_values(y->get_broadcast_size(), seed);
  const TensorPtr w =
      std::make_shared<Tensor>(weights, y->shape, false, TEST_DTAG);
  TensorPtr loss = Tensor::sum(y * w);
  Tensor::backward(loss, true);
  // Nothing but this function still refers to the graph.
  REQUIRE_THROWS(Tensor::backward(loss));
  const std::weak_ptr<Tensor> old = y;
  loss = nullptr;
  y = nullptr;
  REQUIRE(old.expired());

  const std::vector<ParameterPtr> params = m.parameters();
  std::vector<std::vector<real1_f>> grads;
  size_t idle = 0U;
  for (const ParameterPtr &p : params) {
    grads.push_back(p->grad ? to_vector(p->grad) : std::vector<real1_f>());
    idle += !p->grad;
  }
  const std::vector<real1_f> dx = to_vector(x->grad);

  // The input, and then each parameter
  std::vector<real1> direction = get_direction(dx);
  double expected = 0.0;
  for (const double sign : {1.0, -1.0}) {
    std::vector<real1> v = xv;
    for (size_t i = 0U; i < v.size(); ++i) {
      v[i] += R(sign * step) * direction[i];
    }
    expected += sign * loss_at(v) / (2.0 * step);
  }
  check(dx, direction, expected);
  for (size_t k = 0U; k < params.size(); ++k) {
    const ParameterPtr &p = params[k];
    if (grads[k].empty()) {
      continue;
    }
    p->reset_broadcast();
    const StoragePtr original = p->storage;
    const std::vector<real1_f> pv = to_vector(Tensor::detach(p));
    REQUIRE(grads[k].size() == pv.size());
    direction = get_direction(grads[k]);
    expected = 0.0;
    for (const double sign : {1.0, -1.0}) {
      std::vector<real1> v(pv.size());
      for (size_t i = 0U; i < v.size(); ++i) {
        v[i] = R(pv[i]) + R(sign * step) * direction[i];
      }
      p->storage = std::make_shared<Tensor>(v, std::vector<tcapint>{v.size()},
                                            false, TEST_DTAG)
                       ->storage;
      expected += sign * loss_at(xv) / (2.0 * step);
    }
    p->storage = original;
    INFO("parameter " << k << " of " << params.size());
    check(grads[k], direction, expected);
  }

  return idle;
}

TEST_CASE("test_gated_delta_net_gradients") {
  // (With several counts of tokens, since these are handled in parts)
  for (const tcapint T : {1U, 2U, 7U, 9U}) {
    const tcapint B = 2U, d = 6U, vh = 4U;
    GatedDeltaNet m(d, 2U, vh, 3U, 5U);
    m.set_sigmoid_gate(T == 9U);
    const std::vector<real1> xv = random_values(B * T * d, 99U, 2.0f);
    const std::vector<tcapint> shape{B, T, d};
    REQUIRE(check_gradients(m, xv, shape, {}) == 0U);

    // Training gives the same outputs, and leaves no state.
    const TensorPtr x = std::make_shared<Tensor>(xv, shape, false, TEST_DTAG);
    m.train();
    TensorPtr y = m.forward(x);
    const std::vector<real1_f> a = to_vector(y);
    Tensor::release_graph(y);
    m.eval();
    REQUIRE(!m.get_kv_cache_len());
    const std::vector<real1_f> b = to_vector(m.forward(x));
    for (size_t i = 0U; i < a.size(); ++i) {
      REQUIRE(std::abs(a[i] - b[i]) < 1e-4);
    }
  }
}

TEST_CASE("test_mixture_of_experts_gradients") {
  const tcapint B = 2U, T = 3U, d = 6U;
  for (const bool is_normalized : {true, false}) {
    MixtureOfExperts m(d, 8U, 9U, 2U, is_normalized);
    if (!is_normalized) {
      m.set_shared_expert(std::make_shared<SwiGLU>(d, 7U),
                          std::make_shared<Linear>(d, 1U, false));
    }
    const size_t idle =
        check_gradients(m, random_values(B * T * d, 99U, 2.0f), {B, T, d}, {});
    // An expert without tokens has no gradients, and training skips it.
    REQUIRE(!(idle % 3U));
    REQUIRE(idle < 27U);
    m.train();
    Adam opt(R(0.01));
    opt.register_parameters(m.parameters());
    const TensorPtr x = std::make_shared<Tensor>(
        random_values(d, 99U, 2.0f), std::vector<tcapint>{1U, 1U, d}, false,
        TEST_DTAG);
    Tensor::backward(Tensor::sum(m.forward(x)), true);
    adam_step(opt, m.parameters());
    sgd_step(m.parameters(), R(0.01));
    zero_grad(m.parameters());
  }
}

TEST_CASE("test_hyper_decoder_layer_gradients") {
  const tcapint B = 2U, T = 7U, d = 12U, streams = 3U, rank = 5U;
  HyperDecoderLayer m(std::make_shared<HyperConnection>(d, streams, rank),
                      std::make_shared<SwiGLU>(d, 9U),
                      std::make_shared<HyperConnection>(d, streams, rank),
                      std::make_shared<SwiGLU>(d, 20U),
                      make_ngram_layer(d, streams));
  std::vector<symint> ids(B * T);
  for (size_t i = 0U; i < ids.size(); ++i) {
    ids[i] = (symint)((i * 5U) % 9U);
  }
  REQUIRE(check_gradients(m, random_values(B * T * d, 99U, 2.0f), {B, T, d},
                          ids) == 0U);
  REQUIRE(check_gradients(m, random_values(B * T * d * streams, 99U, 2.0f),
                          {B, T, streams * d}, ids) == 0U);

  // The end of a model
  HyperConnection last(d, streams, rank, false);
  REQUIRE(check_gradients(last, random_values(B * T * d * streams, 99U, 2.0f),
                          {B, T, streams * d}, {}) == 0U);
}

TEST_CASE("test_indexed_attention_gradients") {
  const tcapint B = 2U, T = 12U, d = 32U, heads = 4U, hd = 16U;
  MultiHeadAttention m(d, heads, 2U, hd, TEST_DTAG,
                       std::make_shared<RoPE>(hd, 64U, 10000.0f, 8U), 0.0f, -1,
                       true, 0);
  m.set_qk_norm(std::make_shared<RMSNorm>(hd), std::make_shared<RMSNorm>(hd));
  m.set_output_gate(std::make_shared<Linear>(d, heads * hd, false));
  m.set_indexer(std::make_shared<TokenIndexer>(d, 8U, 12U, 4U, 2U));
  const std::vector<real1> xv = random_values(B * T * d, 99U, 2.0f);
  const TensorPtr x = std::make_shared<Tensor>(
      xv, std::vector<tcapint>{B, T, d}, false, TEST_DTAG);
  m.train();
  TensorPtr y = m.forward(x);
  const std::vector<real1_f> a = to_vector(y);
  const std::weak_ptr<Tensor> old = y;
  Tensor::backward(Tensor::sum(y), true);
  y = nullptr;
  REQUIRE(old.expired());
  REQUIRE(m.W_q->weight->grad);
  // (The choice of tokens has no gradient.)
  for (const ParameterPtr &p : m.indexer->parameters()) {
    REQUIRE(!p->grad);
  }
  m.eval();
  const std::vector<real1_f> b = to_vector(m.forward(x));
  for (size_t i = 0U; i < a.size(); ++i) {
    REQUIRE(std::abs(a[i] - b[i]) < 1e-4);
  }
}

TEST_CASE("test_sigmoid_broadcast_gradient") {
  // A gate that is broadcast by the operator after it
  for (const bool is_tanh : {false, true}) {
    const TensorPtr a =
        std::make_shared<Tensor>(std::vector<real1>{R(0.5), R(-1.0)},
                                 std::vector<tcapint>{2U, 1U}, true, TEST_DTAG);
    const TensorPtr b = std::make_shared<Tensor>(
        std::vector<real1>{R(1), R(2), R(3), R(4), R(5), R(6)},
        std::vector<tcapint>{2U, 3U}, false, TEST_DTAG);
    Tensor::backward(
        Tensor::sum((is_tanh ? Tensor::tanh(a) : Tensor::sigmoid(a)) * b));
    const std::vector<real1_f> g = to_vector(a->grad);
    const std::vector<double> x{0.5, -1.0}, sums{9.0, 12.0};
    for (size_t i = 0U; i < 2U; ++i) {
      const double s = 1.0 / (1.0 + std::exp(-x[i])), t = std::tanh(x[i]);
      REQUIRE(std::abs(g[i] - sums[i] * (is_tanh ? (1.0 - t * t)
                                                 : (s * (1.0 - s)))) < 1e-4);
    }
  }
}

TEST_CASE("test_dense_sigmoid") {
  std::vector<real1> v, g;
  for (int i = -2000; i <= 2000; ++i) {
    v.push_back(R(i * 0.05));
  }
  g = v;
  std::vector<real1> x(v.size(), R(2.0));
  dense_gate(x.data(), g.data(), g.size());
  dense_sigmoid(v.data(), v.size());
  for (size_t i = 0U; i < v.size(); ++i) {
    const double e = 1.0 / (1.0 + std::exp(-(double)g[i]));
    REQUIRE(std::abs((double)v[i] - e) <= (4e-7 * e + 1e-37));
    REQUIRE(std::abs((double)x[i] - 2.0 * e) <= (8e-7 * e + 1e-37));
  }
}
