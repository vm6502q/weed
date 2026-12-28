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

#pragma once

#include "enums/device_tag.hpp"
#include "enums/dtype.hpp"
#include "tensors/symbol_tensor.hpp"

#include <vector>

#define SCALAR(v, o)                                                           \
  std::make_shared<Tensor>(v, false, o->storage->device,                       \
                           o->storage->get_device_id())

namespace Weed {
struct Tensor;

typedef std::shared_ptr<Tensor> TensorPtr;

/**
 * Tensor with arbitrary dimensions and autograd
 */
struct Tensor : public BaseTensor {
  NodePtr grad_node;
  TensorPtr grad;
  bool requires_grad;

  Tensor() {}
  Tensor(const std::vector<tcapint> &shp, const std::vector<tcapint> &str,
         const bool &rg = false, const bool &s = true,
         const DType &dtype = DType::REAL,
         const DeviceTag &dtag = DeviceTag::DEFAULT_DEVICE,
         const int64_t &did = -1);
  Tensor(const std::vector<real1> &val, const std::vector<tcapint> &shp,
         const bool &rg = false,
         const DeviceTag &dtag = DeviceTag::DEFAULT_DEVICE,
         const int64_t &did = -1);
  Tensor(const std::vector<complex> &val, const std::vector<tcapint> &shp,
         const bool &rg = false,
         const DeviceTag &dtag = DeviceTag::DEFAULT_DEVICE,
         const int64_t &did = -1);
  Tensor(const real1 &val, const bool &rg = false,
         const DeviceTag &dtag = DeviceTag::DEFAULT_DEVICE,
         const int64_t &did = -1)
      : Tensor(std::vector<real1>{val}, std::vector<tcapint>{1U}, rg, dtag,
               did) {}
  Tensor(const complex &val, const bool &rg = false,
         const DeviceTag &dtag = DeviceTag::DEFAULT_DEVICE,
         const int64_t &did = -1)
      : Tensor(std::vector<complex>{val}, std::vector<tcapint>{1U}, rg, dtag,
               did) {}
  Tensor(const RealSparseVector &val, const std::vector<tcapint> &shp,
         const bool &rg = false);
  Tensor(const ComplexSparseVector &val, const std::vector<tcapint> &shp,
         const bool &rg = false);
  Tensor(const Tensor &orig) { copy(orig); }

  void validate_dtype(const DType &dtype) {
    if (dtype == DType::INT) {
      throw std::invalid_argument("Tensor cannot have DType::INT! (INT is only "
                                  "for SymbolTensor, not arithmetic Tensor.)");
    }
  }

  /**
   * Make this tensor a shallow copy of another
   */
  void copy(const Tensor &cp) {
    // A tensor is a view on storage:
    BaseTensor::copy(cp);
    grad_node = cp.grad_node;
    grad = cp.grad;
    requires_grad = cp.requires_grad;
  }

  static TensorPtr clone(const TensorPtr &a) {
    TensorPtr z = zeros(
        a->shape, false,
        a->storage->is_sparse() &&
            ((a->storage->get_sparse_size() << 1U) < a->storage->size),
        a->storage->dtype, a->storage->device, a->storage->get_device_id());

    return add(z, a);
  }

  void make_gradient(const bool &force_sparse = false);

  /**
   * For broadcast, make this scalar match the shape of a target Tensor
   */
  bool match_shape(const TensorPtr a);

  /**
   * Undo any broadcast that an earlier match_shape() call left behind.
   *
   * match_shape() broadcasts in-place, by growing shape[i] on an index with
   * stride[i] == 0. Such an index still only holds one element of storage, so
   * its "true" extent is 1. (Binary operators apply this to Parameter operands
   * before broadcasting, since a Parameter outlives any single operation.)
   */
  void reset_broadcast() {
    for (size_t i = 0U; i < stride.size(); ++i) {
      if (!stride[i]) {
        shape[i] = 1U;
      }
    }
  }

  /**
   * Materialize all broadcast indices
   */
  void materialize_broadcast();

  /**
   * For internal use, sum the gradient over all broadcast indices
   */
  void reduce_grad_broadcast();

  /**
   * Select a sub-tensor from the position in the outermost tensor index
   */
  TensorPtr operator[](const tcapint &idx) const;

  /**
   * Internally cast this real-value tensor to a complex-value tensor (if
   * necessary)
   */
  void upcast(const DType &dt) { storage = storage->Upcast(dt); }

  /**
   * Cast this CPU-based tensor to a GPU-based one tensor or vice-versa (if
   * necessary)
   */
  TensorPtr cast(const DeviceTag &dt) const {
    TensorPtr cp = std::make_shared<Tensor>(*this);
    if (dt == DeviceTag::CPU) {
      cp->storage = cp->storage->cpu();
    } else if (dt == DeviceTag::GPU) {
      cp->storage = cp->storage->gpu();
    }

    return cp;
  }

  /**
   * Cast this CPU-based tensor to a GPU-based one tensor or vice-versa (if
   * necessary)
   */
  void cast_in_place(const DeviceTag &dt) {
    if (dt == DeviceTag::CPU) {
      storage = storage->cpu();
    } else if (dt == DeviceTag::GPU) {
      storage = storage->gpu();
    }
  }

  /**
   * Remove all dimensions of size 1
   */
  void squeeze() {
    for (size_t i = 0U; i < shape.size(); ++i) {
      if (shape.size() == 1U) {
        break;
      }
      size_t j = shape.size() - (i + 1U);
      if (shape[j] == 1U) {
        shape.erase(shape.begin() + j);
        stride.erase(stride.begin() + j);
      }
    }
  }

  /**
   * Remove a dimension of size 1
   */
  void squeeze(int64_t axis) {
    if (shape.size() == 1U) {
      return;
    }
    while (axis < 0) {
      axis += shape.size();
    }
    if (shape[axis] != 1U) {
      throw std::invalid_argument(
          "Can only Tensor::squeeze() dimensions with size of 1!");
    }

    shape.erase(shape.begin() + axis);
    stride.erase(stride.begin() + axis);
  }

  /**
   * Add a dimension of size 1
   */
  void unsqueeze(int64_t axis) {
    while (axis < 0) {
      axis += shape.size();
    }

    shape.insert(shape.begin() + axis, 1U);
    stride.insert(stride.begin() + axis, 0U);
  }

  /**
   * Tensor initialized with 0
   */
  static TensorPtr zeros(const std::vector<tcapint> &shape,
                         const bool &rg = false, const bool &s = true,
                         const DType &dtype = DType::REAL,
                         const DeviceTag &dtag = DeviceTag::DEFAULT_DEVICE,
                         const int64_t &did = -1) {
    TensorPtr z = std::make_shared<Tensor>(shape, full_contiguous_stride(shape),
                                           rg, s, dtype, dtag, did);
    z->storage->FillZeros();

    return z;
  }

  /**
   * Tensor initialized with 1
   */
  static TensorPtr ones_like(const std::vector<tcapint> &shape,
                             const bool &rg = false, const bool &s = true,
                             const DType &dtype = DType::REAL,
                             const DeviceTag &dtag = DeviceTag::DEFAULT_DEVICE,
                             const int64_t &did = -1) {
    TensorPtr z = std::make_shared<Tensor>(shape, full_contiguous_stride(shape),
                                           rg, s, dtype, dtag, did);
    z->storage->FillOnes();

    return z;
  }

  /**
   * "One hot" (for diagonal gather)
   */
  static TensorPtr one_hot(const SymbolTensorPtr targets,
                           const tcapint vocab_size);

  /**
   * Make a gradient tensor (static)
   */
  static TensorPtr make_gradient(const std::vector<tcapint> &shp, const bool &s,
                                 const DType &dtype, const DeviceTag &dtag,
                                 const int64_t did) {
    // This must be reduced along broadcast dimensions
    // during the backward() step.
    TensorPtr g = std::make_shared<Tensor>(shp, full_contiguous_stride(shp),
                                           false, s, dtype, dtag, did);
    g->storage->FillZeros();

    return g;
  }

  /**
   * Create a new Tensor like the original, but a Scalar, and without Storage
   * value initialization
   */
  static TensorPtr allocate_scalar_like(const Tensor &orig, const bool &rg);

  /**
   * Create a new Tensor like the original, without Storage value initialization
   */
  static TensorPtr allocate_like(const Tensor &orig, const DType &dt,
                                 const bool &rg, const bool &s);

  /**
   * Create a new Tensor like the original, without Storage value initialization
   */
  static TensorPtr allocate_like(const std::vector<tcapint> &shape,
                                 const Tensor &orig, const DType &dt,
                                 const bool &rg, const bool &s);

  /**
   * Create a new Tensor like the original, without Storage value initialization
   */
  static TensorPtr allocate_like(const std::vector<tcapint> &shape,
                                 const std::vector<tcapint> &stride,
                                 const Tensor &orig, const DType &dt,
                                 const bool &rg, const bool &s);

  /**
   * Split tensor into equally-sized chunks along axis
   */
  static std::vector<TensorPtr> chunk(TensorPtr a, const size_t &chunks,
                                      int64_t axis = -1) {
    // Contributed by Elara (the OpenAI custom GPT)
    if (chunks == 0) {
      throw std::invalid_argument("Tensor::chunk: chunks must be > 0");
    }

    if (axis < 0) {
      axis += a->shape.size();
    }
    if (axis < 0 || axis >= (int64_t)a->shape.size()) {
      throw std::invalid_argument("Tensor::chunk: axis out of range");
    }

    const tcapint dim = a->shape[axis];
    if (dim % chunks) {
      throw std::invalid_argument(
          "Tensor::chunk: dimension not divisible by chunks");
    }

    const tcapint chunk_dim = dim / chunks;

    std::vector<TensorPtr> out;
    out.reserve(chunks);

    for (size_t i = 0; i < chunks; ++i) {
      // shallow copy (shared storage)
      TensorPtr t = std::make_shared<Tensor>(*(a.get()));

      t->shape[axis] = chunk_dim;
      t->offset += i * chunk_dim * a->stride[axis];

      out.push_back(t);
    }

    return out;
  }

  /**
   * Return a copy of the tensor with contiguous storage
   */
  static TensorPtr contiguous(const TensorPtr a) {
    if (is_contiguous(a->shape, a->stride)) {
      return a;
    }

    TensorPtr z = zeros(
        a->shape, false,
        a->storage->is_sparse() &&
            ((a->storage->get_sparse_size() << 1U) < a->storage->size),
        a->storage->dtype, a->storage->device, a->storage->get_device_id());

    return add(z, a);
  }

  /**
   * Shallow copy (a view on the same storage) that is cut out of the autograd
   * graph
   */
  static TensorPtr detach(const TensorPtr a) {
    TensorPtr out = std::make_shared<Tensor>(*(a.get()));
    out->grad_node = nullptr;
    out->grad = nullptr;
    out->requires_grad = false;

    return out;
  }

  using BaseTensor::reshape;
  /**
   * Reshape the tensor (with autograd)
   */
  static TensorPtr reshape(const TensorPtr a, const std::vector<symint> &s);
  /**
   * For a view "out" on the same elements as "a", in the same (column-major)
   * order, pass the gradient of "out" back to "a"
   */
  static void make_reshape_node(TensorPtr a, TensorPtr out);

  using BaseTensor::transpose;
  /**
   * If the tensor has exactly two indices, transpose them (with autograd)
   */
  static TensorPtr transpose(const TensorPtr a);

  /**
   * Transpose the two tensor indices (with autograd)
   */
  static TensorPtr transpose(const TensorPtr a, symint i, symint j);
  static void make_transpose_node(TensorPtr a, TensorPtr out, const symint &i,
                                  const symint &j);

  using BaseTensor::flatten;
  /**
   * Flatten the tensor axis (with autograd)
   */
  static TensorPtr flatten(const TensorPtr a, symint axis);

  /**
   * Use autograd to calculate gradients that are in the same graph as this
   * Tensor
   *
   * Every operation of the graph refers to its own output, so a graph keeps
   * itself in memory. With "is_last", each operation is released when it is
   * done. (So, that is right for training, unless the same graph is needed for
   * another call of backward().)
   */
  static void backward(const TensorPtr loss, const bool &is_last = false);
  /**
   * Release the graph of a tensor without calculating gradients
   */
  static void release_graph(const TensorPtr t);

  /**
   * Softmax activation function
   */
  static TensorPtr softmax(const TensorPtr x, symint axis);
  static void make_softmax_node(TensorPtr x, TensorPtr out, symint axis);

  /**
   * Logarithmic softmax activation function
   */
  static TensorPtr logsoftmax(const TensorPtr x, symint axis);
  static void make_logsoftmax_node(TensorPtr x, TensorPtr out, symint axis);

  /**
   * A view into a Tensor along one row
   */
  static TensorPtr slice(TensorPtr a, const int64_t &row);
  static void make_row_slice_node(TensorPtr a, TensorPtr out,
                                  const tcapint &row);
  /**
   * A view into a contiguous sub-range of a Tensor along one axis
   */
  static TensorPtr slice(TensorPtr a, int64_t axis, const tcapint &start,
                         const tcapint &length);
  static void make_slice_node(TensorPtr a, TensorPtr out, const int64_t &axis,
                              const tcapint &start);

  /**
   * Sum of all elements (with autograd)
   */
  static TensorPtr sum(TensorPtr a);
  static void make_sum_node(TensorPtr a, TensorPtr out);

  /**
   * Average of all elements (with autograd)
   */
  static TensorPtr mean(TensorPtr a);
  static void make_mean_node(TensorPtr a, TensorPtr out);

  /**
   * Average of all elements by axis (with autograd)
   */
  static TensorPtr mean(TensorPtr a, symint axis);

  /**
   * Variance of all elements (with autograd)
   */
  static TensorPtr variance(TensorPtr a);

  /**
   * Variance of all elements by axis (with autograd)
   */
  static TensorPtr variance(TensorPtr a, const tcapint &axis);

  /**
   * Standard deviation of all elements (with autograd)
   */
  static TensorPtr stddev(TensorPtr a) { return pow(variance(a), real1(0.5)); }

  /**
   * Standard deviation of all elements by axis (with autograd)
   */
  static TensorPtr stddev(TensorPtr a, const tcapint &axis) {
    return pow(variance(a, axis), real1(0.5));
  }

  /**
   * Sum of all elements by axis (with autograd)
   */
  static TensorPtr sum(TensorPtr a, symint axis);
  static void make_sum_node(TensorPtr a, TensorPtr out, const tcapint &axis);

  /**
   * Maximum of all elements by axis (with autograd)
   */
  static TensorPtr max(TensorPtr a, symint axis);
  /**
   * Minimum of all elements by axis (with autograd)
   */
  static TensorPtr min(TensorPtr a, symint axis);
  static void make_match_node(TensorPtr a, TensorPtr out, const tcapint &axis);

  /**
   * Absolute value (with autograd)
   */
  static TensorPtr abs(TensorPtr a);
  static void make_abs_node(TensorPtr a, TensorPtr out);

  /**
   * Sigmoid activation function (with autograd)
   */
  static TensorPtr sigmoid(TensorPtr a);
  static void make_sigmoid_node(TensorPtr a, TensorPtr out);

  /**
   * Hyberbolic tangent activation function (with autograd)
   */
  static TensorPtr tanh(TensorPtr a);
  static void make_tanh_node(TensorPtr a, TensorPtr out);

  /**
   * Maximum (real) extremum
   */
  static TensorPtr max(TensorPtr a);
  static void make_max_node(TensorPtr a, TensorPtr out);

  /**
   * Minimum (real) extremum
   */
  static TensorPtr min(TensorPtr a);
  static void make_min_node(TensorPtr a, TensorPtr out);

  /**
   * Gaussian linear activation function (WARNING: tanh approximation!)
   */
  static TensorPtr gelu(const TensorPtr x);

  /**
   * Rectified linear activation function (with autograd)
   */
  static TensorPtr relu(TensorPtr a);
  static void make_relu_node(TensorPtr a, TensorPtr out);

  /**
   * Element-wise sine
   */
  static TensorPtr sin(TensorPtr a);
  static void make_sin_node(TensorPtr a, TensorPtr out);

  /**
   * Element-wise cosine
   */
  static TensorPtr cos(TensorPtr a);
  static void make_cos_node(TensorPtr a, TensorPtr out);

  /**
   * Element-wise clamp
   */
  static TensorPtr clamp(TensorPtr a, real1 lo, real1 hi);
  static void make_clamp_node(TensorPtr a, real1 lo, real1 hi, TensorPtr out);

  /**
   * Element-wise addition (with autograd)
   */
  static TensorPtr add(TensorPtr a, TensorPtr b);
  static void make_add_node(TensorPtr a, TensorPtr b, TensorPtr out);

  /**
   * Element-wise multiplication (with autograd)
   */
  static TensorPtr mul(TensorPtr a, TensorPtr b);
  static void make_mul_node(TensorPtr a, TensorPtr b, TensorPtr out);

  /**
   * Matrix multiplication (with autograd)
   */
  static TensorPtr matmul(TensorPtr a, TensorPtr b);
  static void make_matmul_node(TensorPtr a, TensorPtr b, TensorPtr out);
  static void make_batched_matmul_node(TensorPtr a, TensorPtr b, TensorPtr out);

  /**
   * Element-wise subtraction (with autograd)
   */
  static TensorPtr sub(TensorPtr a, TensorPtr b);
  static void make_sub_node(TensorPtr a, TensorPtr b, TensorPtr out);

  /**
   * Element-wise division (with autograd)
   */
  static TensorPtr div(TensorPtr a, TensorPtr b);
  static void make_div_node(TensorPtr a, TensorPtr b, TensorPtr out);

  /**
   * Element-wise power
   */
  static TensorPtr pow(TensorPtr a, real1 p);
  static void make_pow_node(TensorPtr a, real1 p, TensorPtr out);

  /**
   * Element-wise logarithm
   */
  static TensorPtr exp(TensorPtr a, real1 b = E_R1);
  static void make_exp_node(TensorPtr a, real1 log_b, TensorPtr out);

  /**
   * Element-wise logarithm
   */
  static TensorPtr log(TensorPtr a, real1 b = E_R1);
  static void make_log_node(TensorPtr a, real1 inv_log_b, TensorPtr out);
};

inline TensorPtr operator+(TensorPtr left, TensorPtr right) {
  return Tensor::add(left, right);
}
inline TensorPtr operator+(real1 left, TensorPtr right) {
  return Tensor::add(SCALAR(left, right), right);
}
inline TensorPtr operator+(TensorPtr left, real1 right) { return right + left; }
inline TensorPtr operator+(complex left, TensorPtr right) {
  return Tensor::add(SCALAR(left, right), right);
}
inline TensorPtr operator+(TensorPtr left, complex right) {
  return right + left;
}
inline TensorPtr operator-(TensorPtr left, TensorPtr right) {
  return Tensor::sub(left, right);
}
inline TensorPtr operator-(real1 left, TensorPtr right) {
  return Tensor::sub(SCALAR(left, right), right);
}
inline TensorPtr operator-(TensorPtr left, real1 right) {
  return Tensor::sub(left, SCALAR(right, left));
}
inline TensorPtr operator-(complex left, TensorPtr right) {
  return Tensor::sub(SCALAR(left, right), right);
}
inline TensorPtr operator-(TensorPtr left, complex right) {
  return Tensor::sub(left, SCALAR(right, left));
}
inline TensorPtr operator*(TensorPtr left, TensorPtr right) {
  return Tensor::mul(left, right);
}
inline TensorPtr operator*(real1 left, TensorPtr right) {
  return Tensor::mul(SCALAR(left, right), right);
}
inline TensorPtr operator*(TensorPtr left, real1 right) { return right * left; }
inline TensorPtr operator*(complex left, TensorPtr right) {
  return Tensor::mul(SCALAR(left, right), right);
}
inline TensorPtr operator*(TensorPtr left, complex right) {
  return right * left;
}
inline TensorPtr operator/(TensorPtr left, TensorPtr right) {
  return Tensor::div(left, right);
}
inline TensorPtr operator/(real1 left, TensorPtr right) {
  return Tensor::div(SCALAR(left, right), right);
}
inline TensorPtr operator/(TensorPtr left, real1 right) {
  return Tensor::div(left, SCALAR(right, left));
}
inline TensorPtr operator/(complex left, TensorPtr right) {
  return Tensor::div(SCALAR(left, right), right);
}
inline TensorPtr operator/(TensorPtr left, complex right) {
  return Tensor::div(left, SCALAR(right, left));
}
inline TensorPtr operator>>(TensorPtr left, TensorPtr right) {
  return Tensor::matmul(left, right);
}
inline TensorPtr operator<<(TensorPtr right, TensorPtr left) {
  return Tensor::matmul(left, right);
}
inline TensorPtr operator^(TensorPtr base, real1 power) {
  return Tensor::pow(base, power);
}
inline TensorPtr operator^(real1 base, TensorPtr power) {
  return Tensor::exp(power, base);
}
} // namespace Weed
