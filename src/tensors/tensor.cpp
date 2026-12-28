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

#include "autograd/node.hpp"
#include "ops/abs.hpp"
#include "ops/clamp.hpp"
#include "ops/commuting.hpp"
#include "ops/copy_broadcast.hpp"
#include "ops/div.hpp"
#include "ops/in_place.hpp"
#include "ops/logsoftmax.hpp"
#include "ops/matmul.hpp"
#include "ops/pow.hpp"
#include "ops/real_extremum.hpp"
#include "ops/real_unary.hpp"
#include "ops/reduce.hpp"
#include "ops/softmax.hpp"
#include "ops/sub.hpp"
#include "ops/sum.hpp"
#include "tensors/parameter.hpp"
#include "tensors/real_scalar.hpp"

#include "storage/all_storage.hpp"

#include <thread>
#include <unordered_set>

#define GET_REAL(ptr) static_cast<RealScalar *>((ptr).get())->get_item()
#define IS_SPARSE(a)                                                           \
  (a && a->storage->is_sparse() &&                                             \
   ((a->storage->get_sparse_size() << 1U) < a->storage->size))

#if ENABLE_GPU
#define INIT_DEVICE_STORAGE(val, GpuType, CpuType)                             \
  switch (dtag) {                                                              \
  case DeviceTag::GPU:                                                         \
    storage = std::make_shared<GpuType>(val, did);                             \
    break;                                                                     \
  case DeviceTag::CPU:                                                         \
  default:                                                                     \
    storage = std::make_shared<CpuType>(val);                                  \
  }
#else
// There is only one device type available:
#define INIT_DEVICE_STORAGE(val, GpuType, CpuType)                             \
  storage = std::make_shared<CpuType>(val);
#endif

namespace Weed {
#if ENABLE_GPU
#if WEED_ENABLE_ENV_VARS
const tlenint PSTRIDEPOW_DEFAULT =
    (tlenint)(getenv("WEED_PSTRIDEPOW")
                  ? std::stoi(std::string(getenv("WEED_PSTRIDEPOW")))
                  : WEED_PSTRIDEPOW);
const tcapint GSTRIDE =
    (tcapint)(getenv("WEED_GSTRIDE")
                  ? std::stoi(std::string(getenv("WEED_GSTRIDE")))
                  : ((1 << PSTRIDEPOW_DEFAULT) *
                     std::thread::hardware_concurrency()));
#else
const tlenint PSTRIDEPOW_DEFAULT = WEED_PSTRIDEPOW;
const tcapint GSTRIDE =
    (1 << PSTRIDEPOW_DEFAULT) * std::thread::hardware_concurrency();
#endif
#else
// Never auto-switch to a GPU if we don't have one.
const tcapint GSTRIDE = -1;
#endif

void Tensor::make_gradient(const bool &force_sparse) {
  if (!requires_grad) {
    return;
  }

  if (grad) {
    bool is_same_shape = (grad->shape.size() == shape.size());
    if (is_same_shape) {
      for (size_t i = 0U; i < shape.size(); ++i) {
        if (shape[i] != grad->shape[i]) {
          is_same_shape = false;
          break;
        }
      }
    }

    if (is_same_shape) {
      return;
    }
  }

  const tcapint sz = storage->size;
  const tcapint sp = storage->get_sparse_size();
  DeviceTag dtag = DeviceTag::CPU;
  if (sz == sp) {
    if (sz > GSTRIDE) {
      dtag = DeviceTag::GPU;
    }
  } else {
    if ((sp << 1U) > GSTRIDE) {
      dtag = DeviceTag::GPU;
    }
  }

  grad = Tensor::make_gradient(shape, force_sparse || storage->is_sparse(),
                               storage->dtype, dtag, storage->get_device_id());
}

TensorPtr Tensor::one_hot(const SymbolTensorPtr targets,
                          const tcapint vocab_size) {
  // Contributed by (Anthropic) Claude
  const tcapint T = targets->get_broadcast_size();
  // Sparse storage: T nonzero entries in [T, vocab_size]
  RealSparseVector sv;
  for (tcapint t = 0U; t < T; ++t) {
    const tcapint tok = (tcapint)(*static_cast<IntStorage *>(
        targets->storage.get()))[targets->offset + t * targets->stride[0U]];
    // col-major index: t + tok * T
    sv[t + tok * T] = ONE_R1;
  }
  return std::make_shared<Tensor>(sv, std::vector<tcapint>{T, vocab_size});
}

TensorPtr Tensor::allocate_scalar_like(const Tensor &orig, const bool &rg) {
  return allocate_like(std::vector<tcapint>{1U}, std::vector<tcapint>{0U}, orig,
                       orig.storage->dtype, rg, false);
}

TensorPtr Tensor::allocate_like(const Tensor &orig, const DType &dt,
                                const bool &rg, const bool &s) {
  TensorPtr n = allocate_like(orig.shape, full_contiguous_stride(orig.shape),
                              orig, dt, rg, s);

  return n;
}

TensorPtr Tensor::allocate_like(const std::vector<tcapint> &shp,
                                const Tensor &orig, const DType &dt,
                                const bool &rg, const bool &s) {
  return allocate_like(shp, full_contiguous_stride(shp), orig, dt, rg, s);
}

TensorPtr Tensor::allocate_like(const std::vector<tcapint> &shp,
                                const std::vector<tcapint> &strd,
                                const Tensor &orig, const DType &dt,
                                const bool &rg, const bool &s) {
  const DeviceTag dtag = orig.storage->device;
  const int64_t did = orig.storage->get_device_id();

  return std::make_shared<Tensor>(shp, strd, rg, s, dt, dtag, did);
}

Tensor::Tensor(const std::vector<tcapint> &shp,
               const std::vector<tcapint> &strd, const bool &rg, const bool &s,
               const DType &dtype, const DeviceTag &_dtag, const int64_t &did)
    : BaseTensor(shp, full_contiguous_stride(shp)), grad_node(nullptr),
      requires_grad(rg) {

  validate_dtype(dtype);

  const tcapint size = get_size();
  DeviceTag dtag = _dtag;
  if (dtag == DEFAULT_DEVICE) {
    if (size > GSTRIDE) {
      dtag = DeviceTag::GPU;
    } else {
      dtag = DeviceTag::CPU;
    }
  }

  if (s && (dtag == DeviceTag::CPU)) {
    switch (dtype) {
    case DType::COMPLEX:
      storage = std::make_shared<SparseCpuComplexStorage>(size);
      break;
    case DType::REAL:
    default:
      storage = std::make_shared<SparseCpuRealStorage>(size);
    }
  } else {
    switch (dtype) {
    case DType::COMPLEX:
#if ENABLE_GPU
      INIT_DEVICE_STORAGE(size, GpuComplexStorage, CpuComplexStorage);
#else
      storage = std::make_shared<CpuComplexStorage>(size);
#endif
      break;
    case DType::REAL:
    default:
#if ENABLE_GPU
      INIT_DEVICE_STORAGE(size, GpuRealStorage, CpuRealStorage);
#else
      storage = std::make_shared<CpuRealStorage>(size);
#endif
    }
    storage->FillZeros();
  }
}

Tensor::Tensor(const std::vector<real1> &val, const std::vector<tcapint> &shp,
               const bool &rg, const DeviceTag &_dtag, const int64_t &did)
    : BaseTensor(shp, full_contiguous_stride(shp)), grad_node(nullptr),
      requires_grad(rg) {

  const tcapint size = get_size();

  if (size != val.size()) {
    throw std::invalid_argument("Tensor value initializer vector must have "
                                "same size as implied by shape and stride!");
  }

  DeviceTag dtag = _dtag;
  if (dtag == DEFAULT_DEVICE) {
    if (size > GSTRIDE) {
      dtag = DeviceTag::GPU;
    } else {
      dtag = DeviceTag::CPU;
    }
  }

#if ENABLE_GPU
  INIT_DEVICE_STORAGE(val, GpuRealStorage, CpuRealStorage);
#else
  storage = std::make_shared<CpuRealStorage>(val);
#endif
}

Tensor::Tensor(const std::vector<complex> &val, const std::vector<tcapint> &shp,
               const bool &rg, const DeviceTag &_dtag, const int64_t &did)
    : BaseTensor(shp, full_contiguous_stride(shp)), grad_node(nullptr),
      requires_grad(rg) {

  const tcapint size = get_size();

  if (size != val.size()) {
    throw std::invalid_argument("Tensor value initializer vector must have "
                                "same size as implied by shape and stride!");
  }

  DeviceTag dtag = _dtag;
  if (dtag == DEFAULT_DEVICE) {
    if (size > GSTRIDE) {
      dtag = DeviceTag::GPU;
    } else {
      dtag = DeviceTag::CPU;
    }
  }

#if ENABLE_GPU
  INIT_DEVICE_STORAGE(val, GpuComplexStorage, CpuComplexStorage);
#else
  storage = std::make_shared<CpuComplexStorage>(val);
#endif
}

Tensor::Tensor(const RealSparseVector &val, const std::vector<tcapint> &shp,
               const bool &rg)
    : BaseTensor(shp, full_contiguous_stride(shp)), grad_node(nullptr),
      requires_grad(rg) {
  storage = std::make_shared<SparseCpuRealStorage>(val, get_size());
}
Tensor::Tensor(const ComplexSparseVector &val, const std::vector<tcapint> &shp,
               const bool &rg)
    : BaseTensor(shp, full_contiguous_stride(shp)), grad_node(nullptr),
      requires_grad(rg) {
  storage = std::make_shared<SparseCpuComplexStorage>(val, get_size());
}

TensorPtr Tensor::operator[](const tcapint &idx) const {
  if (idx >= shape.back()) {
    throw std::invalid_argument("Tensor index out-of-range!");
  }

  TensorPtr v = std::make_shared<Tensor>(*this);
  v->offset += idx * stride.back();
  v->shape.pop_back();
  v->stride.pop_back();

  if (v->shape.empty()) {
    v->shape = {1U};
    v->stride = {0U};
  }

  return v;
}

// A Parameter outlives the operation it is used in, but match_shape()
// broadcasts in-place. Without this, a Linear bias (or LayerNorm gamma, etc.)
// that was once broadcast against a (B, T, ...) input keeps that extent, and
// then every later input with B == 1 or T == 1 is itself (wrongly) broadcast
// up to the stale (B, T, ...). (Temporaries that are deliberately broadcast,
// as in the autograd closures, are not Parameters, and are left alone.)
static inline void reset_parameter_broadcast(const TensorPtr &t) {
  if (dynamic_cast<Parameter *>(t.get())) {
    t->reset_broadcast();
  }
}

std::vector<TensorPtr> filterParents(const std::vector<TensorPtr> &parents) {
  std::vector<TensorPtr> filtered;
  for (TensorPtr p : parents) {
    if (p->requires_grad) {
      filtered.push_back(p);
    }
  }

  return filtered;
}

bool Tensor::match_shape(const TensorPtr a) {
  if (shape.size() > a->shape.size()) {
    return false;
  }

  std::vector<tcapint> osh = shape;
  std::vector<tcapint> ost = stride;
  std::vector<tcapint> nsh = a->shape;

  std::reverse(osh.begin(), osh.end());
  std::reverse(ost.begin(), ost.end());
  std::reverse(nsh.begin(), nsh.end());

  for (size_t i = 0U; i < osh.size(); ++i) {
    if ((osh[i] != nsh[i]) && ost[i]) {
      return false;
    }
  }

  ost.resize(nsh.size());
  std::reverse(ost.begin(), ost.end());

  shape = a->shape;
  stride = ost;

  return true;
}

void Tensor::materialize_broadcast() {
  bool needs = false;
  for (size_t i = 0; i < shape.size(); ++i) {
    if (shape[i] > 1U && stride[i] == 0) {
      needs = true;
      break;
    }
  }
  if (!needs) {
    return;
  }

  TensorPtr tmp = Tensor::allocate_like(shape, *this, storage->dtype,
                                        requires_grad, storage->is_sparse());

  // copy via kernel (broadcast-aware read)
  Weed::copy_broadcast(*tmp, *this);

  *this = *tmp;
}

void Tensor::reduce_grad_broadcast() {
  if (!requires_grad || !grad) {
    throw std::domain_error(
        "Called Tensor::reduce_grad_broadcast() on a node instance without a "
        "gradient Tensor! (This should be called only during autograd.)");
  }

  for (symint i = stride.size() - 1; i >= 0; --i) {
    if (stride[i]) {
      continue;
    }

    grad = sum(grad, i);
  }
}

// All operations that lead to a tensor, each after everything that it needs
static std::vector<NodePtr> sort_graph(const TensorPtr &t) {
  std::vector<NodePtr> topo;
  std::unordered_set<Node *> seen;

  std::function<void(const NodePtr &)> dfs = [&](const NodePtr &n) {
    if (!n || seen.count(n.get())) {
      return;
    }

    seen.insert(n.get());
    for (auto &p : n->parents) {
      if (p && p->grad_node) {
        dfs(p->grad_node);
      }
    }
    topo.push_back(n);
  };

  dfs(t->grad_node);

  return topo;
}

static void release_node(NodePtr &n) {
  n->backward = []() {
    throw std::domain_error("This autograd graph was already released!");
  };
  n->parents.clear();
  n = nullptr;
}

void Tensor::backward(TensorPtr loss, const bool &is_last) {
  if (!loss || !loss->requires_grad) {
    return;
  }

  // Seed gradient
  loss->grad->storage->FillOnes();

  std::vector<NodePtr> topo = sort_graph(loss);
  for (auto it = topo.rbegin(); it != topo.rend(); ++it) {
    (*it)->backward();
    if (is_last) {
      release_node(*it);
    }
  }
}

void Tensor::release_graph(const TensorPtr t) {
  if (!t) {
    return;
  }

  std::vector<NodePtr> topo = sort_graph(t);
  for (auto it = topo.rbegin(); it != topo.rend(); ++it) {
    release_node(*it);
  }
}

TensorPtr Tensor::softmax(const TensorPtr x, symint axis) {
  while (axis < 0) {
    axis += x->shape.size();
  }
  const bool rg = x->requires_grad;
  TensorPtr out = allocate_like(*x, x->storage->dtype, rg, IS_SPARSE(x));
  Weed::softmax((tcapint)axis, *x, *out);
  if (rg) {
    make_softmax_node(x, out, axis);
  }
  return out;
}

void Tensor::make_softmax_node(TensorPtr x, TensorPtr out, symint axis) {
  out->make_gradient();
  out->grad_node = std::make_shared<Node>(std::vector<TensorPtr>{x}, [x, out,
                                                                      axis]() {
    const DeviceTag dtag = get_dtag_by_presidence({x, out, x->grad, out->grad});

    TensorPtr x_grad = x->grad->cast(dtag);
    TensorPtr out_cast = out->cast(dtag);
    TensorPtr out_grad = out->grad->cast(dtag);

    Weed::softmax_grad(axis, *(x_grad.get()), *(out_cast.get()),
                       *(out_grad.get()));

    x->grad = x_grad;
  });
}

TensorPtr Tensor::logsoftmax(const TensorPtr x, symint axis) {
  while (axis < 0) {
    axis += x->shape.size();
  }
  const bool rg = x->requires_grad;
  TensorPtr out = allocate_like(*x, x->storage->dtype, rg, IS_SPARSE(x));
  Weed::logsoftmax((tcapint)axis, *x, *out);
  if (rg) {
    make_logsoftmax_node(x, out, axis);
  }
  return out;
}

void Tensor::make_logsoftmax_node(TensorPtr x, TensorPtr out, symint axis) {
  out->make_gradient();
  out->grad_node = std::make_shared<Node>(std::vector<TensorPtr>{x}, [x, out,
                                                                      axis]() {
    const DeviceTag dtag = get_dtag_by_presidence({x, out, x->grad, out->grad});

    TensorPtr x_grad = x->grad->cast(dtag);
    TensorPtr out_cast = out->cast(dtag);
    TensorPtr out_grad = out->grad->cast(dtag);

    Weed::logsoftmax_grad(axis, *(x_grad.get()), *(out_cast.get()),
                          *(out_grad.get()));

    x->grad = x_grad;
  });
}

// A view made by copying the Tensor struct shares the "grad" and "grad_node" of
// its source. That is only right while the view keeps the shape of its source:
// as soon as the view is the parent of another node, make_gradient() gives it
// a gradient of its own (for its own shape), and nothing passes that gradient
// back to the source. So, a view with a new shape or stride needs its own
// autograd node.
static TensorPtr make_view(const TensorPtr &a) {
  TensorPtr out = std::make_shared<Tensor>(*(a.get()));
  out->grad_node = nullptr;
  out->grad = nullptr;

  return out;
}

TensorPtr Tensor::reshape(const TensorPtr a_, const std::vector<symint> &s) {
  // (If "a_" isn't contiguous, this is a copy, with its own autograd node.)
  const TensorPtr a = contiguous(a_);
  TensorPtr out = make_view(a);
  out->reshape(s);

  if (a->requires_grad) {
    make_reshape_node(a, out);
  }

  return out;
}

TensorPtr Tensor::flatten(const TensorPtr a_, symint axis) {
  const TensorPtr a = contiguous(a_);
  TensorPtr out = make_view(a);
  out->flatten(axis);

  if (a->requires_grad) {
    make_reshape_node(a, out);
  }

  return out;
}

void Tensor::make_reshape_node(TensorPtr a, TensorPtr out) {
  out->make_gradient();
  out->grad_node =
      std::make_shared<Node>(std::vector<TensorPtr>{a}, [a, out]() {
        const DeviceTag dtag = get_dtag_by_presidence({a->grad, out->grad});
        TensorPtr a_grad = a->grad->cast(dtag);
        TensorPtr out_grad = detach(out->grad->cast(dtag));

        if (out_grad->get_broadcast_size() != a_grad->get_broadcast_size()) {
          throw std::domain_error(
              "Tensor::reshape() gradient size does not match its source!");
        }

        // Same elements, in the same (column-major) order
        out_grad->shape = a_grad->shape;
        out_grad->stride = a_grad->stride;

        a_grad->upcast(out_grad->storage->dtype);
        Weed::add_in_place(*(a_grad.get()), *(out_grad.get()));
        a->grad = a_grad;
      });
}

TensorPtr Tensor::transpose(const TensorPtr a) {
  TensorPtr out = make_view(a);
  const bool is_vector = (a->shape.size() == 1U);
  out->transpose();

  if (a->requires_grad) {
    if (is_vector) {
      // (n) -> (1, n) is just a reshape
      make_reshape_node(a, out);
    } else {
      make_transpose_node(a, out, 0, 1);
    }
  }

  return out;
}

TensorPtr Tensor::transpose(const TensorPtr a, symint i, symint j) {
  TensorPtr out = make_view(a);
  out->transpose(i, j);

  if (a->requires_grad) {
    make_transpose_node(a, out, i, j);
  }

  return out;
}

void Tensor::make_transpose_node(TensorPtr a, TensorPtr out, const symint &i,
                                 const symint &j) {
  out->make_gradient();
  out->grad_node =
      std::make_shared<Node>(std::vector<TensorPtr>{a}, [a, out, i, j]() {
        const DeviceTag dtag = get_dtag_by_presidence({a->grad, out->grad});
        TensorPtr a_grad = a->grad->cast(dtag);
        // Transposing the gradient of the view (back) lines it up with "a".
        TensorPtr out_grad = detach(out->grad->cast(dtag));
        out_grad->transpose(i, j);

        a_grad->upcast(out_grad->storage->dtype);
        Weed::add_in_place(*(a_grad.get()), *(out_grad.get()));
        a->grad = a_grad;
      });
}

TensorPtr Tensor::slice(TensorPtr a, const int64_t &row) {
  const bool rg = a->requires_grad;

  TensorPtr out = std::make_shared<Tensor>(*(a.get()));
  out->offset += row * a->stride[0U];
  out->shape[0U] = 1U;

  // Remove dimension BEFORE making grad node
  out->shape.erase(out->shape.begin());
  out->stride.erase(out->stride.begin());

  if (rg) {
    make_row_slice_node(a, out, row);
  }

  return out;
}

void Tensor::make_row_slice_node(TensorPtr a, TensorPtr out,
                                 const tcapint &row) {
  out->make_gradient();
  out->grad_node =
      std::make_shared<Node>(std::vector<TensorPtr>{a}, [a, out, row]() {
        const DeviceTag dtag = get_dtag_by_presidence({a, a->grad, out->grad});

        TensorPtr a_grad = a->grad->cast(dtag);
        TensorPtr out_grad = out->grad->cast(dtag);

        TensorPtr row_view = Tensor::slice(a_grad, row)->cast(dtag);

        Weed::add_in_place(*(row_view.get()), *(out_grad.get()));

        a->grad = a_grad;
      });
}

// Contributed by Elara (the OpenAI custom GPT)
TensorPtr Tensor::slice(TensorPtr a, int64_t axis, const tcapint &start,
                        const tcapint &length) {

  while (axis < 0) {
    axis += a->shape.size();
  }

  if (axis >= (int64_t)a->shape.size()) {
    throw std::invalid_argument("Tensor::slice: axis out of range");
  }

  if (start < 0 || length <= 0 || start + length > a->shape[axis]) {
    throw std::invalid_argument("Tensor::slice: invalid range");
  }

  const bool rg = a->requires_grad;
  TensorPtr out = std::make_shared<Tensor>(*(a.get()));

  out->offset += start * a->stride[axis];
  out->shape[axis] = length;

  if (rg) {
    make_slice_node(a, out, axis, start);
  }

  return out;
}

void Tensor::make_slice_node(TensorPtr a, TensorPtr out, const int64_t &axis,
                             const tcapint &start) {
  out->make_gradient();
  out->grad_node = std::make_shared<Node>(
      std::vector<TensorPtr>{a}, [a, out, axis, start]() {
        const DeviceTag dtag = get_dtag_by_presidence({a, a->grad, out->grad});

        TensorPtr a_grad = a->grad->cast(dtag);
        TensorPtr out_grad = out->grad->cast(dtag);

        // Create zero tensor same shape as parent
        TensorPtr tmp = allocate_like(*(a_grad.get()), a_grad->storage->dtype,
                                      false, IS_SPARSE(out_grad));

        // Create view into tmp matching slice region
        TensorPtr tmp_slice =
            slice(tmp, axis, start, out_grad->shape[axis])->cast(dtag);

        // Copy gradient into correct region
        Weed::add_in_place(*(tmp_slice.get()), *(out_grad.get()));

        Weed::add_in_place(*(a_grad.get()), *(tmp.get()));

        a->grad = a_grad;
      });
}

TensorPtr Tensor::sum(TensorPtr a) {
  const bool rg = a->requires_grad;
  TensorPtr out = allocate_scalar_like(*(a.get()), rg);

  Weed::sum(*(a.get()), *(out.get()));

  if (rg) {
    make_sum_node(a, out);
  }

  return out;
}

void Tensor::make_sum_node(TensorPtr a, TensorPtr out) {
  out->make_gradient();
  out->grad_node =
      std::make_shared<Node>(std::vector<TensorPtr>{a}, [a, out]() {
        const DeviceTag dtag = get_dtag_by_presidence({a->grad, out->grad});
        TensorPtr a_grad = a->grad->cast(dtag);
        TensorPtr out_grad = out->grad->cast(dtag);
        // da += dout  (broadcast)
        out_grad->match_shape(a_grad);
        a_grad->upcast(out_grad->storage->dtype);
        Weed::add_in_place(*(a_grad.get()), *(out_grad.get()));
        a->grad = a_grad;
      });
}

TensorPtr Tensor::mean(TensorPtr a) {
  const bool rg = a->requires_grad;
  TensorPtr out = allocate_scalar_like(*(a.get()), rg);

  Weed::mean(*(a.get()), *(out.get()));

  if (rg) {
    make_mean_node(a, out);
  }

  return out;
}

void Tensor::make_mean_node(TensorPtr a, TensorPtr out) {
  out->make_gradient();
  out->grad_node =
      std::make_shared<Node>(std::vector<TensorPtr>{a}, [a, out]() {
        const DeviceTag dtag = get_dtag_by_presidence({a->grad, out->grad});
        TensorPtr a_grad = a->grad->cast(dtag);
        TensorPtr out_grad = out->grad->cast(dtag);
        // da += dout / N   (broadcast)
        out_grad->match_shape(a_grad);
        a_grad->upcast(out_grad->storage->dtype);
        TensorPtr s =
            SCALAR((real1)(ONE_R1 / (real1)a->get_broadcast_size()), out_grad);
        // (A binary operator picks its own device, by operand size, so its
        // result has to be brought back to the device of this node.)
        TensorPtr tmp = (s * out_grad)->cast(dtag);
        Weed::add_in_place(*(a_grad.get()), *(tmp.get()));
        a->grad = a_grad;
      });
}

TensorPtr Tensor::sum(TensorPtr a, symint axis) {
  while (axis < 0) {
    axis += a->shape.size();
  }

  const size_t p_stride = a->stride[axis];
  if (!p_stride || (a->shape[axis] == 1U)) {
    a->shape[axis] = 1U;

    return a;
  }

  a = contiguous(a);

  const bool rg = a->requires_grad;
  std::vector<tcapint> shp = a->shape;
  std::vector<tcapint> str = a->stride;
  shp[axis] = 1U;
  str[axis] = 0U;
  size_t j = axis + 1;
  while ((j < str.size()) && !str[j]) {
    ++j;
  }
  if (j < str.size()) {
    const size_t o_stride = str[j] / p_stride;
    for (; j < str.size(); ++j) {
      str[j] /= o_stride;
    }
  }

  TensorPtr out =
      allocate_like(shp, str, *(a.get()), a->storage->dtype, rg, IS_SPARSE(a));
  Weed::reduce(axis, *(a.get()), *(out.get()));

  if (rg) {
    make_sum_node(a, out, axis);
  }

  return out;
}

void Tensor::make_sum_node(TensorPtr a, TensorPtr out, const tcapint &axis) {
  out->make_gradient();
  out->grad_node =
      std::make_shared<Node>(std::vector<TensorPtr>{a}, [a, out, axis]() {
        const DeviceTag dtag = get_dtag_by_presidence({a->grad, out->grad});

        TensorPtr dx = a->grad->cast(dtag);
        TensorPtr dy = std::make_shared<Tensor>(*(out->grad.get()))->cast(dtag);

        TensorPtr _a = a->cast(dtag);

        // re-insert reduced axis
        if (dy->shape.size() < _a->shape.size()) {
          dy->unsqueeze(axis);
        }
        dx->match_shape(_a);
        dx->materialize_broadcast();
        dy->match_shape(dx);

        dx->upcast(dy->storage->dtype);
        Weed::reduce_grad(axis, *dx, *_a, *dy);

        a->grad = dx;
        a->reduce_grad_broadcast();
      });
}

TensorPtr Tensor::mean(TensorPtr a, symint axis) {
  while (axis < 0) {
    axis += a->shape.size();
  }

  // A broadcast index (stride 0) repeats one value, which is its own mean.
  const real1 n = a->stride[axis] ? (real1)(a->shape[axis]) : (real1)1;

  // sum() keeps the reduced index with extent 1, and it returns "a" itself
  // when there is nothing to reduce, so the result must not be reshaped in
  // place: that would also reshape the caller's tensor.
  return sum(a, axis) / n;
}

TensorPtr Tensor::variance(TensorPtr a) {
  return ((a - mean(a)) ^ real1(2)) / (real1)(a->get_broadcast_size());
}

TensorPtr Tensor::variance(TensorPtr a, const tcapint &axis) {
  TensorPtr tmp = a - mean(a, axis);

  return mean(tmp * tmp, axis);
}

TensorPtr Tensor::max(TensorPtr a, symint axis) {
  while (axis < 0) {
    axis += a->shape.size();
  }

  const size_t p_stride = a->stride[axis];
  if (!p_stride || (a->shape[axis] == 1U)) {
    a->shape[axis] = 1U;

    return a;
  }

  a = contiguous(a);

  const bool rg = a->requires_grad;
  std::vector<tcapint> shp = a->shape;
  std::vector<tcapint> str = a->stride;
  shp[axis] = 1U;
  str[axis] = 0U;
  size_t j = axis + 1;
  while ((j < str.size()) && !str[j]) {
    ++j;
  }
  if (j < str.size()) {
    const size_t o_stride = str[j] / p_stride;
    for (; j < str.size(); ++j) {
      str[j] /= o_stride;
    }
  }

  TensorPtr out =
      allocate_like(shp, str, *(a.get()), a->storage->dtype, rg, IS_SPARSE(a));
  Weed::max(axis, *(a.get()), *(out.get()));

  if (rg) {
    make_match_node(a, out, axis);
  }

  return out;
}

TensorPtr Tensor::min(TensorPtr a, symint axis) {
  while (axis < 0) {
    axis += a->shape.size();
  }

  const size_t p_stride = a->stride[axis];
  if (!p_stride || (a->shape[axis] == 1U)) {
    a->shape[axis] = 1U;

    return a;
  }

  a = contiguous(a);

  const bool rg = a->requires_grad;
  std::vector<tcapint> shp = a->shape;
  std::vector<tcapint> str = a->stride;
  shp[axis] = 1U;
  str[axis] = 0U;
  size_t j = axis + 1;
  while ((j < str.size()) && !str[j]) {
    ++j;
  }
  if (j < str.size()) {
    const size_t o_stride = str[j] / p_stride;
    for (; j < str.size(); ++j) {
      str[j] /= o_stride;
    }
  }

  TensorPtr out =
      allocate_like(shp, str, *(a.get()), a->storage->dtype, rg, IS_SPARSE(a));
  Weed::min(axis, *(a.get()), *(out.get()));

  if (rg) {
    make_match_node(a, out, axis);
  }

  return out;
}

void Tensor::make_match_node(TensorPtr a, TensorPtr out, const tcapint &axis) {
  out->make_gradient();
  out->grad_node =
      std::make_shared<Node>(std::vector<TensorPtr>{a}, [a, out, axis]() {
        const DeviceTag dtag = get_dtag_by_presidence({a->grad, out->grad});

        TensorPtr dx = a->grad->cast(dtag);
        TensorPtr dy = std::make_shared<Tensor>(*(out->grad.get()))->cast(dtag);

        TensorPtr _a = a->cast(dtag);

        // re-insert reduced axis
        if (dy->shape.size() < _a->shape.size()) {
          dy->unsqueeze(axis);
        }
        dx->match_shape(_a);
        dx->materialize_broadcast();
        dy->match_shape(dx);

        dx->upcast(dy->storage->dtype);
        TensorPtr _out = out->cast(dtag);
        Weed::match_grad(axis, *dx, *_a, *dy, *_out);

        a->grad = dx;
        a->reduce_grad_broadcast();
      });
}

TensorPtr Tensor::abs(TensorPtr a) {
  const bool rg = a->requires_grad;
  TensorPtr out = allocate_like(*(a.get()), DType::REAL, rg, IS_SPARSE(a));

  Weed::abs(*(a.get()), *(out.get()));

  if (rg) {
    make_abs_node(a, out);
  }

  return out;
}

void Tensor::make_abs_node(TensorPtr a, TensorPtr out) {
  out->make_gradient();
  out->grad_node =
      std::make_shared<Node>(std::vector<TensorPtr>{a}, [a, out]() {
        const DeviceTag dtag = get_dtag_by_presidence({a, a->grad, out->grad});
        TensorPtr _a = a->cast(dtag);
        TensorPtr a_grad = a->grad->cast(dtag);
        TensorPtr out_grad = out->grad->cast(dtag);
        a_grad->upcast(out_grad->storage->dtype);
        Weed::abs_grad(*(a_grad.get()), *(_a.get()), *(out_grad.get()));
        a->grad = a_grad;
      });
}

TensorPtr Tensor::gelu(const TensorPtr x) {
  const real1 k0 = real1(0.5);
  const real1 k1 = real1(0.044715);
  const real1 k2 = real1(0.7978845608028654); // sqrt(2/pi)

  TensorPtr x3 = x * x * x;
  TensorPtr inner = k2 * (x + k1 * x3);
  TensorPtr t = Tensor::tanh(inner);

  return k0 * x * (Tensor::ones_like(x->shape) + t);
}

TensorPtr Tensor::relu(TensorPtr a) {
  const bool rg = a->requires_grad;
  TensorPtr out =
      allocate_like(*(a.get()), a->storage->dtype, rg, IS_SPARSE(a));

  Weed::relu(*(a.get()), *(out.get()));

  if (rg) {
    make_relu_node(a, out);
  }

  return out;
}

void Tensor::make_relu_node(TensorPtr a, TensorPtr out) {
  out->make_gradient();
  out->grad_node =
      std::make_shared<Node>(std::vector<TensorPtr>{a}, [a, out]() {
        const DeviceTag dtag = get_dtag_by_presidence({a, a->grad, out->grad});
        TensorPtr _a = a->cast(dtag);
        TensorPtr a_grad = a->grad->cast(dtag);
        TensorPtr out_grad = out->grad->cast(dtag);
        a_grad->upcast(out_grad->storage->dtype);
        Weed::relu_grad(*(a_grad.get()), *(_a.get()), *(out_grad.get()));
        a->grad = a_grad;
      });
}

// A later operator with a larger tensor might have left this one with a
// broadcast shape. (Its gradient is reduced to the original shape again.)
static TensorPtr without_broadcast(const TensorPtr &t) {
  TensorPtr out = make_view(t);
  out->reset_broadcast();

  return out;
}

TensorPtr Tensor::sigmoid(TensorPtr a) {
  const bool rg = a->requires_grad;
  TensorPtr out =
      allocate_like(*(a.get()), a->storage->dtype, rg, IS_SPARSE(a));

  Weed::sigmoid(*(a.get()), *(out.get()));

  if (rg) {
    make_sigmoid_node(a, out);
  }

  return out;
}

void Tensor::make_sigmoid_node(TensorPtr a, TensorPtr out) {
  out->make_gradient();
  out->grad_node = std::make_shared<Node>(std::vector<TensorPtr>{a}, [a,
                                                                      out]() {
    const DeviceTag dtag = get_dtag_by_presidence({out, a->grad, out->grad});
    TensorPtr a_grad = a->grad->cast(dtag);
    TensorPtr out_grad = out->grad->cast(dtag);
    TensorPtr _out = without_broadcast(out)->cast(dtag);
    a_grad->upcast(out_grad->storage->dtype);
    Weed::sigmoid_grad(*(a_grad.get()), *(_out.get()), *(out_grad.get()));
    a->grad = a_grad;
  });
}

TensorPtr Tensor::tanh(TensorPtr a) {
  const bool rg = a->requires_grad;
  TensorPtr out =
      allocate_like(*(a.get()), a->storage->dtype, rg, IS_SPARSE(a));

  Weed::tanh(*(a.get()), *(out.get()));

  if (rg) {
    make_tanh_node(a, out);
  }

  return out;
}

void Tensor::make_tanh_node(TensorPtr a, TensorPtr out) {
  out->make_gradient();
  out->grad_node = std::make_shared<Node>(std::vector<TensorPtr>{a}, [a,
                                                                      out]() {
    const DeviceTag dtag = get_dtag_by_presidence({out, a->grad, out->grad});
    TensorPtr a_grad = a->grad->cast(dtag);
    TensorPtr out_grad = out->grad->cast(dtag);
    TensorPtr _out = without_broadcast(out)->cast(dtag);
    a_grad->upcast(out_grad->storage->dtype);
    Weed::tanh_grad(*(a_grad.get()), *(_out.get()), *(out_grad.get()));
    a->grad = a_grad;
  });
}

TensorPtr Tensor::sin(TensorPtr a) {
  const bool rg = a->requires_grad;
  TensorPtr out =
      allocate_like(*(a.get()), a->storage->dtype, rg, IS_SPARSE(a));

  Weed::sin(*(a.get()), *(out.get()));

  if (rg) {
    make_sin_node(a, out);
  }

  return out;
}

void Tensor::make_sin_node(TensorPtr a, TensorPtr out) {
  out->make_gradient();
  out->grad_node =
      std::make_shared<Node>(std::vector<TensorPtr>{a}, [a, out]() {
        const DeviceTag dtag = get_dtag_by_presidence({a, a->grad, out->grad});
        TensorPtr _a = a->cast(dtag);
        TensorPtr a_grad = a->grad->cast(dtag);
        TensorPtr out_grad = out->grad->cast(dtag);
        a_grad->upcast(out_grad->storage->dtype);
        Weed::sin_grad(*(a_grad.get()), *(_a.get()), *(out_grad.get()));
        a->grad = a_grad;
      });
}

TensorPtr Tensor::cos(TensorPtr a) {
  const bool rg = a->requires_grad;
  TensorPtr out =
      allocate_like(*(a.get()), a->storage->dtype, rg, IS_SPARSE(a));

  Weed::cos(*(a.get()), *(out.get()));

  if (rg) {
    make_cos_node(a, out);
  }

  return out;
}

void Tensor::make_cos_node(TensorPtr a, TensorPtr out) {
  out->make_gradient();
  out->grad_node =
      std::make_shared<Node>(std::vector<TensorPtr>{a}, [a, out]() {
        const DeviceTag dtag = get_dtag_by_presidence({a, a->grad, out->grad});
        TensorPtr _a = a->cast(dtag);
        TensorPtr a_grad = a->grad->cast(dtag);
        TensorPtr out_grad = out->grad->cast(dtag);
        a_grad->upcast(out_grad->storage->dtype);
        Weed::cos_grad(*(a_grad.get()), *(_a.get()), *(out_grad.get()));
        a->grad = a_grad;
      });
}

TensorPtr Tensor::max(TensorPtr a) {
  const bool rg = a->requires_grad;
  TensorPtr out = allocate_scalar_like(*(a.get()), rg);

  Weed::max(*(a.get()), *(out.get()));

  if (rg) {
    make_max_node(a, out);
  }

  return out;
}

void Tensor::make_max_node(TensorPtr a, TensorPtr out) {
  out->make_gradient();
  a->make_gradient(true);
  out->grad_node = std::make_shared<Node>(std::vector<TensorPtr>{a}, [a,
                                                                      out]() {
    const DeviceTag dtag = get_dtag_by_presidence({a, out, a->grad, out->grad});
    TensorPtr _a = a->cast(dtag);
    TensorPtr _out = out->cast(dtag);
    TensorPtr a_grad = a->grad->cast(dtag);
    TensorPtr out_grad = out->grad->cast(dtag);
    out_grad->match_shape(a_grad);
    a_grad->upcast(out_grad->storage->dtype);
    Weed::max_grad(*(a_grad.get()), *(_a.get()), *(out_grad.get()),
                   *(_out.get()));
    a->grad = a_grad;
  });
}

TensorPtr Tensor::min(TensorPtr a) {
  const bool rg = a->requires_grad;
  TensorPtr out = allocate_scalar_like(*(a.get()), rg);

  Weed::min(*(a.get()), *(out.get()));

  if (rg) {
    make_min_node(a, out);
  }

  return out;
}

void Tensor::make_min_node(TensorPtr a, TensorPtr out) {
  out->make_gradient();
  a->make_gradient(true);
  out->grad_node = std::make_shared<Node>(std::vector<TensorPtr>{a}, [a,
                                                                      out]() {
    const DeviceTag dtag = get_dtag_by_presidence({a, out, a->grad, out->grad});
    TensorPtr _a = a->cast(dtag);
    TensorPtr _out = out->cast(dtag);
    TensorPtr a_grad = a->grad->cast(dtag);
    TensorPtr out_grad = out->grad->cast(dtag);
    out_grad->match_shape(a_grad);
    a_grad->upcast(out_grad->storage->dtype);
    Weed::min_grad(*(a_grad.get()), *(_a.get()), *(out_grad.get()),
                   *(_out.get()));
    a->grad = a_grad;
  });
}

TensorPtr Tensor::clamp(TensorPtr a, real1 lo, real1 hi) {
  const bool rg = a->requires_grad;
  TensorPtr out =
      allocate_like(*(a.get()), a->storage->dtype, rg, IS_SPARSE(a));

  Weed::clamp(*(a.get()), lo, hi, *(out.get()));

  if (rg) {
    make_clamp_node(a, lo, hi, out);
  }

  return out;
}

void Tensor::make_clamp_node(TensorPtr a, real1 lo, real1 hi, TensorPtr out) {
  out->make_gradient();
  out->grad_node =
      std::make_shared<Node>(std::vector<TensorPtr>{a}, [a, out, lo, hi]() {
        const DeviceTag dtag = get_dtag_by_presidence({a, a->grad, out->grad});
        TensorPtr _a = a->cast(dtag);
        TensorPtr a_grad = a->grad->cast(dtag);
        TensorPtr out_grad = out->grad->cast(dtag);
        a_grad->upcast(out_grad->storage->dtype);
        Weed::clamp_grad(*(a_grad.get()), *(_a.get()), *(out_grad.get()), lo,
                         hi);
        a->grad = a_grad;
      });
}

TensorPtr Tensor::add(TensorPtr a, TensorPtr b) {
  const DeviceTag dtag = get_dtag_by_presidence({a, b});
  a->cast_in_place(dtag);
  b->cast_in_place(dtag);
  const bool rg = a->requires_grad || b->requires_grad;
  const bool s = IS_SPARSE(a) && IS_SPARSE(b);
  const DType dt = get_dtype_by_presidence({a, b});
  reset_parameter_broadcast(a);
  reset_parameter_broadcast(b);
  if (!a->match_shape(b) && !b->match_shape(a)) {
    throw std::invalid_argument("Tensor shape mismatch in add!");
  }
  TensorPtr out = Tensor::allocate_like(a->shape, *(a.get()), dt, rg, s);

  Weed::add(*(a.get()), *(b.get()), *(out.get()));

  if (rg) {
    make_add_node(a, b, out);
  }

  return out;
}

void Tensor::make_add_node(TensorPtr a, TensorPtr b, TensorPtr out) {
  out->make_gradient();
  out->grad_node = std::make_shared<Node>(filterParents({a, b}), [a, b, out]() {
    std::vector<BaseTensorPtr> p{out->grad};
    if (a->requires_grad) {
      p.push_back(a->grad);
    }
    if (b->requires_grad) {
      p.push_back(b->grad);
    }
    const DeviceTag dtag = get_dtag_by_presidence(p);
    TensorPtr out_grad = out->grad->cast(dtag);
    if (a->requires_grad) {
      TensorPtr a_grad = a->grad->cast(dtag);
      a_grad->upcast(out_grad->storage->dtype);
      a_grad->match_shape(out_grad);
      a_grad->materialize_broadcast();
      Weed::add_in_place(*(a_grad.get()), *(out_grad.get()));
      a->grad = a_grad;
      a->reduce_grad_broadcast();
    }
    if (b->requires_grad) {
      TensorPtr b_grad = b->grad->cast(dtag);
      b_grad->upcast(out_grad->storage->dtype);
      b_grad->match_shape(out_grad);
      b_grad->materialize_broadcast();
      Weed::add_in_place(*(b_grad.get()), *(out_grad.get()));
      b->grad = b_grad;
      b->reduce_grad_broadcast();
    }
  });
}

TensorPtr Tensor::mul(TensorPtr a, TensorPtr b) {
  const DeviceTag dtag = get_dtag_by_presidence({a, b});
  a->cast_in_place(dtag);
  b->cast_in_place(dtag);
  const bool rg = a->requires_grad || b->requires_grad;
  const bool s = IS_SPARSE(a) && IS_SPARSE(b);
  const DType dt = get_dtype_by_presidence({a, b});
  reset_parameter_broadcast(a);
  reset_parameter_broadcast(b);
  if (!a->match_shape(b) && !b->match_shape(a)) {
    throw std::invalid_argument("Tensor shape mismatch in mul!");
  }
  TensorPtr out = Tensor::allocate_like(a->shape, *(a.get()), dt, rg, s);

  Weed::mul(*(a.get()), *(b.get()), *(out.get()));

  if (rg) {
    make_mul_node(a, b, out);
  }

  return out;
}

void Tensor::make_mul_node(TensorPtr a, TensorPtr b, TensorPtr out) {
  out->make_gradient();
  out->grad_node = std::make_shared<Node>(filterParents({a, b}), [a, b, out]() {
    std::vector<BaseTensorPtr> p{out->grad};
    if (a->requires_grad) {
      p.push_back(a->grad);
      p.push_back(b);
    }
    if (b->requires_grad) {
      p.push_back(b->grad);
      p.push_back(a);
    }
    const DeviceTag dtag = get_dtag_by_presidence(p);
    TensorPtr out_grad = out->grad->cast(dtag);
    if (a->requires_grad) {
      TensorPtr _b = b->cast(dtag);
      TensorPtr a_grad = a->grad->cast(dtag);
      const DType &dt = get_dtype_by_presidence({_b, out_grad});
      a_grad->upcast(dt);
      a_grad->match_shape(out_grad);
      a_grad->materialize_broadcast();
      TensorPtr tmp =
          Tensor::allocate_like(*(a_grad.get()), dt, false, IS_SPARSE(b));
      Weed::mul(*(out_grad.get()), *(_b.get()), *(tmp.get()));
      Weed::add_in_place(*(a_grad.get()), *(tmp.get()));
      a->grad = a_grad;
      a->reduce_grad_broadcast();
    }
    if (b->requires_grad) {
      TensorPtr _a = a->cast(dtag);
      TensorPtr b_grad = b->grad->cast(dtag);
      const DType &dt = get_dtype_by_presidence({_a, out_grad});
      b_grad->upcast(dt);
      b_grad->match_shape(out_grad);
      b_grad->materialize_broadcast();
      TensorPtr tmp =
          Tensor::allocate_like(*(b_grad.get()), dt, false, IS_SPARSE(a));
      Weed::mul(*(out_grad.get()), *(_a.get()), *(tmp.get()));
      Weed::add_in_place(*(b_grad.get()), *(tmp.get()));
      b->grad = b_grad;
      b->reduce_grad_broadcast();
    }
  });
}

TensorPtr Tensor::matmul(TensorPtr a, TensorPtr b) {
  if (a->shape.size() < 2U) {
    throw std::invalid_argument("Tensor::matmul requires a to have rank >= 2");
  }

  const bool rg = a->requires_grad || b->requires_grad;
  const bool s = IS_SPARSE(a) && IS_SPARSE(b);
  const DType dt = get_dtype_by_presidence({a, b});

  if (a->shape.size() > 2U && b->shape.size() > 2U) {
    if (a->shape.size() != b->shape.size()) {
      throw std::invalid_argument("batched matmul rank mismatch");
    }

    size_t rank = a->shape.size();

    // Check batch dims
    for (size_t i = 0; i < rank - 2; ++i) {
      if (a->shape[i] != b->shape[i]) {
        throw std::invalid_argument("batched matmul batch mismatch");
      }
    }

    symint M = a->shape[rank - 2];
    symint K = a->shape[rank - 1];
    symint K2 = b->shape[rank - 2];
    symint N = b->shape[rank - 1];

    if (K != K2) {
      throw std::invalid_argument("batched matmul inner dim mismatch");
    }

    symint batch = 1;
    for (size_t i = 0; i < rank - 2; ++i) {
      batch *= a->shape[i];
    }

    // reshape to 3D (as views that are not part of the autograd graph: the
    // whole batch gets a single autograd node, below)
    // (The operands might be on different devices.)
    const DeviceTag dtag = get_dtag_by_presidence({a, b});
    TensorPtr a3 = reshape(detach(a), {batch, M, K})->cast(dtag);
    TensorPtr b3 = reshape(detach(b), {batch, K, N})->cast(dtag);

    // allocate output
    std::vector<tcapint> out_shape;
    for (size_t i = 0; i < rank - 2; ++i) {
      out_shape.push_back(a->shape[i]);
    }
    out_shape.push_back(M);
    out_shape.push_back(N);

    TensorPtr out = allocate_like(out_shape, full_contiguous_stride(out_shape),
                                  *(a3.get()), dt, rg, s);

    TensorPtr out3 = reshape(detach(out), {batch, M, N});

    // loop over batch
    for (symint i = 0; i < batch; ++i) {
      TensorPtr ai = slice(a3, i);
      TensorPtr bi = slice(b3, i);
      TensorPtr oi = slice(out3, i);

      Weed::matmul(*(ai.get()), *(bi.get()), *(oi.get()));
    }

    if (rg) {
      make_batched_matmul_node(a, b, out);
    }

    return out;
  }

  const bool needs_flatten = (a->shape.size() > 2U);

  const symint K = a->shape.back();
  const symint M = a->shape[a->shape.size() - 2];
  const symint N = b->shape[1U];

  if ((symint)(b->shape[0U]) != K) {
    throw std::invalid_argument("matmul dimension mismatch");
  }

  if (b->shape.size() < 2U) {
    b->unsqueeze(1U);
  }

  symint batch = 1;
  for (size_t i = 0; i < a->shape.size() - 2; ++i) {
    batch *= a->shape[i];
  }

  TensorPtr a2 = a;
  if (needs_flatten) {
    // (This view is not part of the autograd graph: the node is on "a".)
    a2 = reshape(detach(a), {batch * M, K});
  }

  const DeviceTag dtag = get_dtag_by_presidence({a2, b});
  a2->cast_in_place(dtag);
  b->cast_in_place(dtag);

  const tcapint as0 = a2->shape[0U];
  const tcapint bs1 = b->shape[1U];
  const std::vector<tcapint> shp = {as0, bs1};
  const std::vector<tcapint> str = {1U, as0};
  TensorPtr out = allocate_like(shp, str, *(a2.get()), dt, rg, s);

  Weed::matmul(*(a2.get()), *(b.get()), *(out.get()));

  if (needs_flatten) {
    std::vector<symint> final_shape;
    for (size_t i = 0; i < a->shape.size() - 2; ++i) {
      final_shape.push_back(a->shape[i]);
    }
    final_shape.push_back(M);
    final_shape.push_back(N);

    // "out" is new, so reshape it in-place
    out->reshape(final_shape);
  }

  if (rg) {
    make_matmul_node(a, b, out);
  }

  return out;
}

void Tensor::make_matmul_node(TensorPtr a, TensorPtr b, TensorPtr out) {
  out->make_gradient();
  out->grad_node = std::make_shared<Node>(filterParents({a, b}), [a, b, out]() {
    std::vector<BaseTensorPtr> p{out->grad};
    if (a->requires_grad) {
      p.push_back(a->grad);
      p.push_back(b);
    }
    if (b->requires_grad) {
      p.push_back(b->grad);
      p.push_back(a);
    }
    const DeviceTag dtag = get_dtag_by_presidence(p);
    TensorPtr out_grad = out->grad->cast(dtag);

    const bool needs_flatten = (a->shape.size() > 2U);
    const symint K = a->shape.back();
    const symint M = a->shape[a->shape.size() - 2];
    const symint N = b->shape[1U];

    symint batch = 1;
    for (size_t i = 0; i < a->shape.size() - 2; ++i) {
      batch *= a->shape[i];
    }

    TensorPtr a2 = a;
    TensorPtr out_grad2 = out_grad;

    if (needs_flatten) {
      a2 = reshape(detach(a), {batch * M, K})->cast(dtag);
      out_grad2 = reshape(detach(out_grad), {batch * M, N})->cast(dtag);
    }

    if (a->requires_grad) {
      TensorPtr a_grad = a->grad->cast(dtag);
      TensorPtr bt = transpose(detach(b))->cast(dtag);

      const DType &dt = get_dtype_by_presidence({b, out_grad});
      TensorPtr tmp = Tensor::allocate_like(
          std::vector<tcapint>{(tcapint)(batch * M),
                               (tcapint)K}, // 2D flattened shape
          std::vector<tcapint>{1U, (tcapint)(batch * M)}, *(a2.get()), dt,
          false, IS_SPARSE(out_grad));

      Weed::matmul(*(out_grad2.get()), *(bt.get()), *(tmp.get()));

      if (needs_flatten) {
        std::vector<symint> a_shape(a->shape.size());
        for (size_t i = 0U; i < a_shape.size(); ++i) {
          a_shape[i] = (symint)(a->shape[i]);
        }
        tmp = reshape(tmp, a_shape); // restore (..., M, K)
      }

      a_grad->upcast(dt);
      Weed::add_in_place(*(a_grad.get()), *(tmp.get()));
      a->grad = a_grad;
    }

    if (b->requires_grad) {
      TensorPtr b_grad = b->grad->cast(dtag);
      TensorPtr at = transpose(detach(a2))->cast(dtag);

      const DType &dt = get_dtype_by_presidence({a, out_grad});
      TensorPtr tmp = Tensor::allocate_like(*(b_grad.get()), dt, false,
                                            IS_SPARSE(out_grad));

      Weed::matmul(*(at.get()), *(out_grad2.get()), *(tmp.get()));

      b_grad->upcast(dt);
      Weed::add_in_place(*(b_grad.get()), *(tmp.get()));
      b->grad = b_grad;
    }
  });
}

// Autograd for batched matmul: for every matrix "i" of the batch,
// da_i += dout_i @ b_i^T and db_i += a_i^T @ dout_i
void Tensor::make_batched_matmul_node(TensorPtr a, TensorPtr b, TensorPtr out) {
  out->make_gradient();
  out->grad_node = std::make_shared<Node>(filterParents({a, b}), [a, b, out]() {
    std::vector<BaseTensorPtr> p{out->grad};
    if (a->requires_grad) {
      p.push_back(a->grad);
      p.push_back(b);
    }
    if (b->requires_grad) {
      p.push_back(b->grad);
      p.push_back(a);
    }
    const DeviceTag dtag = get_dtag_by_presidence(p);

    const size_t rank = a->shape.size();
    const symint M = a->shape[rank - 2U];
    const symint K = a->shape[rank - 1U];
    const symint N = b->shape[rank - 1U];
    symint batch = 1;
    for (size_t i = 0U; i < (rank - 2U); ++i) {
      batch *= a->shape[i];
    }

    // The gradient of "out" is contiguous, and so is the gradient of each
    // operand, so (in column-major order) index "i" of the flattened batch
    // indices is the same matrix in all of them.
    TensorPtr out_grad3 = reshape(detach(out->grad->cast(dtag)), {batch, M, N});

    if (a->requires_grad) {
      TensorPtr a_grad = a->grad->cast(dtag);
      TensorPtr b3 = reshape(detach(b), {batch, K, N})->cast(dtag);

      const DType &dt = get_dtype_by_presidence({b, out_grad3});
      const std::vector<tcapint> shp{(tcapint)batch, (tcapint)M, (tcapint)K};
      TensorPtr tmp = allocate_like(shp, full_contiguous_stride(shp),
                                    *(out_grad3.get()), dt, false, false);

      for (symint i = 0; i < batch; ++i) {
        TensorPtr bt = slice(b3, i);
        bt->transpose();
        Weed::matmul(*(slice(out_grad3, i).get()), *(bt.get()),
                     *(slice(tmp, i).get()));
      }

      tmp->shape = a_grad->shape;
      tmp->stride = a_grad->stride;

      a_grad->upcast(dt);
      Weed::add_in_place(*(a_grad.get()), *(tmp.get()));
      a->grad = a_grad;
    }

    if (b->requires_grad) {
      TensorPtr b_grad = b->grad->cast(dtag);
      TensorPtr a3 = reshape(detach(a), {batch, M, K})->cast(dtag);

      const DType &dt = get_dtype_by_presidence({a, out_grad3});
      const std::vector<tcapint> shp{(tcapint)batch, (tcapint)K, (tcapint)N};
      TensorPtr tmp = allocate_like(shp, full_contiguous_stride(shp),
                                    *(out_grad3.get()), dt, false, false);

      for (symint i = 0; i < batch; ++i) {
        TensorPtr at = slice(a3, i);
        at->transpose();
        Weed::matmul(*(at.get()), *(slice(out_grad3, i).get()),
                     *(slice(tmp, i).get()));
      }

      tmp->shape = b_grad->shape;
      tmp->stride = b_grad->stride;

      b_grad->upcast(dt);
      Weed::add_in_place(*(b_grad.get()), *(tmp.get()));
      b->grad = b_grad;
    }
  });
}

TensorPtr Tensor::sub(TensorPtr a, TensorPtr b) {
  const DeviceTag dtag = get_dtag_by_presidence({a, b});
  a->cast_in_place(dtag);
  b->cast_in_place(dtag);
  const bool rg = a->requires_grad || b->requires_grad;
  const bool s = IS_SPARSE(a) && IS_SPARSE(b);
  const DType dt = get_dtype_by_presidence({a, b});
  reset_parameter_broadcast(a);
  reset_parameter_broadcast(b);
  if (!a->match_shape(b) && !b->match_shape(a)) {
    throw std::invalid_argument("Tensor shape mismatch in sub!");
  }
  TensorPtr out = Tensor::allocate_like(a->shape, *(a.get()), dt, rg, s);

  Weed::sub(*(a.get()), *(b.get()), *(out.get()));

  if (rg) {
    make_sub_node(a, b, out);
  }

  return out;
}

void Tensor::make_sub_node(TensorPtr a, TensorPtr b, TensorPtr out) {
  out->make_gradient();
  out->grad_node = std::make_shared<Node>(filterParents({a, b}), [a, b, out]() {
    std::vector<BaseTensorPtr> p{out->grad};
    if (a->requires_grad) {
      p.push_back(a->grad);
    }
    if (b->requires_grad) {
      p.push_back(b->grad);
    }
    const DeviceTag dtag = get_dtag_by_presidence(p);
    TensorPtr out_grad = out->grad->cast(dtag);
    if (a->requires_grad) {
      TensorPtr a_grad = a->grad->cast(dtag);
      a_grad->upcast(out_grad->storage->dtype);
      a_grad->match_shape(out_grad);
      a_grad->materialize_broadcast();
      Weed::add_in_place(*(a_grad.get()), *(out_grad.get()));
      a->grad = a_grad;
      a->reduce_grad_broadcast();
    }
    if (b->requires_grad) {
      TensorPtr b_grad = b->grad->cast(dtag);
      b_grad->upcast(out_grad->storage->dtype);
      b_grad->match_shape(out_grad);
      b_grad->materialize_broadcast();
      Weed::sub_in_place(*(b_grad.get()), *(out_grad.get()));
      b->grad = b_grad;
      b->reduce_grad_broadcast();
    }
  });
}

TensorPtr Tensor::div(TensorPtr a, TensorPtr b) {
  const DeviceTag dtag = get_dtag_by_presidence({a, b});
  a->cast_in_place(dtag);
  b->cast_in_place(dtag);
  const bool rg = a->requires_grad || b->requires_grad;
  const bool s = IS_SPARSE(a) && IS_SPARSE(b);
  const DType dt = get_dtype_by_presidence({a, b});
  reset_parameter_broadcast(a);
  reset_parameter_broadcast(b);
  if (!a->match_shape(b) && !b->match_shape(a)) {
    throw std::invalid_argument("Tensor shape mismatch in div!");
  }
  TensorPtr out = Tensor::allocate_like(a->shape, *(a.get()), dt, rg, s);

  Weed::div(*(a.get()), *(b.get()), *(out.get()));

  if (rg) {
    make_div_node(a, b, out);
  }

  return out;
}

void Tensor::make_div_node(TensorPtr a, TensorPtr b, TensorPtr out) {
  out->make_gradient();
  out->grad_node = std::make_shared<Node>(filterParents({a, b}), [a, b, out]() {
    std::vector<BaseTensorPtr> p{b, out->grad};
    if (a->requires_grad) {
      p.push_back(a->grad);
    }
    if (b->requires_grad) {
      p.push_back(b->grad);
      p.push_back(a);
    }
    const DeviceTag dtag = get_dtag_by_presidence(p);
    TensorPtr _b = b->cast(dtag);
    TensorPtr out_grad = out->grad->cast(dtag);
    if (a->requires_grad) {
      TensorPtr a_grad = a->grad->cast(dtag);
      const DType &dt = get_dtype_by_presidence({_b, out_grad});
      a_grad->upcast(dt);
      a_grad->match_shape(out_grad);
      a_grad->materialize_broadcast();
      TensorPtr tmp =
          Tensor::allocate_like(*(a_grad.get()), dt, false, IS_SPARSE(b));
      Weed::div(*(out_grad.get()), *(_b.get()), *(tmp.get()));
      Weed::add_in_place(*(a_grad.get()), *(tmp.get()));
      a->grad = a_grad;
      a->reduce_grad_broadcast();
    }
    if (b->requires_grad) {
      TensorPtr _a = a->cast(dtag);
      TensorPtr b_grad = b->grad->cast(dtag);
      const DType &dt = get_dtype_by_presidence({_b, _a, out_grad});
      b_grad->upcast(dt);
      b_grad->match_shape(_a);
      b_grad->materialize_broadcast();
      TensorPtr b_sqr = Tensor::allocate_like(*(_b.get()), _b->storage->dtype,
                                              false, IS_SPARSE(b));
      Weed::mul(*(_b.get()), *(_b.get()), *(b_sqr.get()));
      // d(a / b)/db = -a / b^2, by the chain rule times the gradient of "out"
      TensorPtr num =
          Tensor::allocate_like(*(b_grad.get()), dt, false, IS_SPARSE(a));
      Weed::mul(*(out_grad.get()), *(_a.get()), *(num.get()));
      TensorPtr tmp =
          Tensor::allocate_like(*(b_grad.get()), dt, false, IS_SPARSE(a));
      Weed::div(*(num.get()), *(b_sqr.get()), *(tmp.get()));
      Weed::sub_in_place(*(b_grad.get()), *(tmp.get()));
      b->grad = b_grad;
      b->reduce_grad_broadcast();
    }
  });
}

TensorPtr Tensor::pow(TensorPtr a, real1 p) {
  const bool rg = a->requires_grad;
  TensorPtr out =
      allocate_like(*(a.get()), a->storage->dtype, rg, IS_SPARSE(a));

  Weed::pow(*(a.get()), p, *(out.get()));

  if (rg) {
    make_pow_node(a, p, out);
  }

  return out;
}

void Tensor::make_pow_node(TensorPtr x, real1 p, TensorPtr y) {
  y->make_gradient();
  y->grad_node = std::make_shared<Node>(std::vector<TensorPtr>{x}, [x, p, y]() {
    const DeviceTag dtag = get_dtag_by_presidence({x, y, x->grad, y->grad});

    TensorPtr dx = x->grad->cast(dtag);
    TensorPtr dy = std::make_shared<Tensor>(*(y->grad.get()))->cast(dtag);

    TensorPtr _x = x->cast(dtag);
    TensorPtr _y = y->cast(dtag);

    _y->match_shape(_x);
    _x->match_shape(_y);
    dy->match_shape(_y);
    dx->match_shape(_y);
    dx->materialize_broadcast();

    TensorPtr dy_y = Tensor::allocate_like(*(dy.get()), dy->storage->dtype,
                                           false, IS_SPARSE(dy));
    Weed::mul(*(dy.get()), *(_y.get()), *(dy_y.get()));

    TensorPtr s = SCALAR(p, dy_y);
    // (A binary operator picks its own device, by operand size, so its result
    // has to be brought back to the device of this node.)
    TensorPtr dy_y_p = (s * dy_y)->cast(dtag);

    TensorPtr r = Tensor::allocate_like(*(dx.get()), dy_y_p->storage->dtype,
                                        false, IS_SPARSE(dy_y_p));
    Weed::div(*(dy_y_p.get()), *(_x.get()), *(r.get()));

    dx->upcast(r->storage->dtype);
    Weed::add_in_place(*(dx.get()), *(r.get()));
    x->grad = dx;
    x->reduce_grad_broadcast();
  });
}

TensorPtr Tensor::exp(TensorPtr a, real1 b) {
  const bool rg = a->requires_grad;
  TensorPtr out =
      allocate_like(*(a.get()), a->storage->dtype, rg, IS_SPARSE(a));

  Weed::exp(*(a.get()), b, *(out.get()));

  if (rg) {
    make_exp_node(a, (real1)std::log((real1_s)b), out);
  }

  return out;
}

void Tensor::make_exp_node(TensorPtr x, real1 log_b, TensorPtr y) {
  y->make_gradient();
  y->grad_node =
      std::make_shared<Node>(std::vector<TensorPtr>{x}, [x, log_b, y]() {
        const DeviceTag dtag = get_dtag_by_presidence({y, x->grad, y->grad});

        TensorPtr dx = x->grad->cast(dtag);
        TensorPtr dy = std::make_shared<Tensor>(*(y->grad.get()))->cast(dtag);

        TensorPtr _y = y->cast(dtag);

        dy->match_shape(_y);
        dx->match_shape(_y);
        dx->materialize_broadcast();

        TensorPtr s = SCALAR(log_b, dy);
        // (A binary operator picks its own device, by operand size, so its
        // result has to be brought back to the device of this node.)
        TensorPtr dy_v = (s * dy)->cast(dtag);

        TensorPtr r = Tensor::allocate_like(*(dx.get()), dy_v->storage->dtype,
                                            false, IS_SPARSE(dy_v));
        Weed::mul(*(dy_v.get()), *(_y.get()), *(r.get()));

        dx->upcast(r->storage->dtype);
        Weed::add_in_place(*(dx.get()), *(r.get()));
        x->grad = dx;
        x->reduce_grad_broadcast();
      });
}

TensorPtr Tensor::log(TensorPtr a, real1 b) {
  const bool rg = a->requires_grad;
  TensorPtr out =
      allocate_like(*(a.get()), a->storage->dtype, rg, IS_SPARSE(a));

  Weed::log(*(a.get()), b, *(out.get()));

  if (rg) {
    make_log_node(a, (real1)(ONE_R1 / std::log((real1_s)b)), out);
  }

  return out;
}

void Tensor::make_log_node(TensorPtr x, real1 inv_log_b, TensorPtr y) {
  y->make_gradient();
  y->grad_node =
      std::make_shared<Node>(std::vector<TensorPtr>{x}, [x, inv_log_b, y]() {
        const DeviceTag dtag = get_dtag_by_presidence({x, x->grad, y->grad});

        TensorPtr dx = x->grad->cast(dtag);
        TensorPtr dy = std::make_shared<Tensor>(*(y->grad.get()))->cast(dtag);

        TensorPtr _x = x->cast(dtag);

        dy->match_shape(_x);
        dx->match_shape(_x);
        dx->materialize_broadcast();

        TensorPtr s = SCALAR(inv_log_b, dy);
        // (A binary operator picks its own device, by operand size, so its
        // result has to be brought back to the device of this node.)
        TensorPtr dy_v = (s * dy)->cast(dtag);

        TensorPtr r = Tensor::allocate_like(*(dx.get()), dy_v->storage->dtype,
                                            false, IS_SPARSE(dy_v));
        Weed::div(*(dy_v.get()), *(_x.get()), *(r.get()));

        dx->upcast(r->storage->dtype);
        Weed::add_in_place(*(dx.get()), *(r.get()));
        x->grad = dx;
        x->reduce_grad_broadcast();
      });
}
} // namespace Weed
