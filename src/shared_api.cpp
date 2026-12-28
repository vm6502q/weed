//////////////////////////////////////////////////////////////////////////////////////
//
// (C) Daniel Strano and the Qrack contributors 2017-2023. All rights reserved.
//
// Licensed under the GNU Lesser General Public License V3.
// See LICENSE.md in the project root or
// https://www.gnu.org/licenses/lgpl-3.0.en.html for details.

#include "shared_api.hpp"

#include "autograd/adam.hpp"
#include "autograd/cross_entropy_loss.hpp"
#include "autograd/sgd.hpp"
#include "modules/module.hpp"
#include "storage/cpu_real_storage.hpp"
#include "storage/cpu_storage.hpp"
#include "tensors/symbol_tensor.hpp"

#include <algorithm>
#include <cmath>
#include <fstream>
#include <iostream>
#include <limits>
#include <mutex>

#define META_LOCK_GUARD()                                                      \
  const std::lock_guard<std::mutex> meta_lock(meta_operation_mutex)

#if WEED_CPP_STD > 13
#define MODULE_LOCK_GUARD(mid)                                                 \
  std::unique_ptr<const std::lock_guard<std::mutex>> module_lock;              \
  if (true) {                                                                  \
    std::lock(meta_operation_mutex, module_results[mid]->mtx);                 \
    const std::lock_guard<std::mutex> metaLock(meta_operation_mutex,           \
                                               std::adopt_lock);               \
    module_lock = std::make_unique<const std::lock_guard<std::mutex>>(         \
        module_results[mid]->mtx, std::adopt_lock);                            \
  }
#else
#define MODULE_LOCK_GUARD(mid)                                                 \
  std::unique_ptr<const std::lock_guard<std::mutex>> module_lock;              \
  if (true) {                                                                  \
    std::lock(meta_operation_mutex, module_results[mid]->mtx);                 \
    const std::lock_guard<std::mutex> metaLock(meta_operation_mutex,           \
                                               std::adopt_lock);               \
    module_lock = std::unique_ptr<const std::lock_guard<std::mutex>>(          \
        new const std::lock_guard<std::mutex>(module_results[mid]->mtx,        \
                                              std::adopt_lock));               \
  }
#endif

#define MODULE_LOCK_GUARD_VOID(mid)                                            \
  MODULE_LOCK_GUARD(mid);                                                      \
  if ((mid >= module_results.size()) || !module_results[mid]) {                \
    std::cout << "Invalid argument: module ID not found!" << std::endl;        \
    meta_error = 2;                                                            \
    return;                                                                    \
  }

#define MODULE_LOCK_GUARD_INT(mid)                                             \
  MODULE_LOCK_GUARD(mid);                                                      \
  if ((mid >= module_results.size()) || !module_results[mid]) {                \
    std::cout << "Invalid argument: module ID not found!" << std::endl;        \
    meta_error = 2;                                                            \
    return 0U;                                                                 \
  }

using namespace Weed;

struct ModuleResult {
  std::mutex mtx;
  ModulePtr m;
  TensorPtr t;
  // Created on the first Adam step, and kept between steps
  std::unique_ptr<Adam> adam;
  int error;
  ModuleResult(ModulePtr a) : m(a), t(nullptr), error(0) {}
};
typedef std::unique_ptr<ModuleResult> ModuleResultPtr;

std::mutex meta_operation_mutex;
int meta_error = 0;

std::vector<ModuleResultPtr> module_results;

// Contributed by (Anthropic) Claude
/// One forward and backward pass, then "step" on the parameters. Returns the
/// loss from before the step (or NaN on failure, with the module error set).
template <typename Fn>
static double train_step_impl(ModuleResult &r, uintw n, const uintw *shape,
                              const intw *input_ids, uintw n_target,
                              const intw *target_ids, Fn step) {
  double loss_value = std::numeric_limits<double>::quiet_NaN();

  try {
    // 1. Switch to training mode
    r.m->train();

    // 2. Build input SymbolTensor (same as forward_int)
    std::vector<tcapint> sh(n);
    tcapint size = 1U;
    for (size_t i = 0U; i < n; ++i) {
      sh[i] = (tcapint)shape[i];
      size *= sh[i];
    }
    if (!n || !size || (n_target != size)) {
      throw std::invalid_argument(
          "Training needs one target for each input, and at least one input!");
    }
    const std::vector<symint> v(input_ids, input_ids + size);
    SymbolTensorPtr x = std::make_shared<SymbolTensor>(v, sh);

    const std::vector<symint> tgt(target_ids, target_ids + n_target);
    SymbolTensorPtr targets = std::make_shared<SymbolTensor>(
        tgt, std::vector<tcapint>{(tcapint)n_target});

    // 3. Forward pass
    TensorPtr logits = r.m->forward(x);
    // logits shape: [1, seq_len, vocab_size]
    const symint vocab_size = (symint)logits->shape.back();
    for (const symint &t : tgt) {
      if ((t < 0) || (t >= vocab_size)) {
        throw std::invalid_argument("Target ID is outside of the vocabulary!");
      }
    }

    // 4. Cross-entropy loss over target_ids
    // For each position t, loss += -log(softmax(logits[0,t,:])[target_ids[t]])
    TensorPtr loss = cross_entropy_loss(logits, targets);
    const StoragePtr ls = loss->storage->cpu();
    const double l =
        (double)(*static_cast<RealStorage *>(ls.get()))[loss->offset];
    if (!std::isfinite(l)) {
      // (Stop before the update, which would ruin every parameter.)
      throw std::domain_error("Training loss is not finite!");
    }

    // 5. Backward pass
    Tensor::backward(loss);

    // 6. Optimizer update
    step(r.m->parameters());

    loss_value = l;
  } catch (const std::exception &ex) {
    std::cout << ex.what() << std::endl;
    r.error = 1;
  }

  // 7. Back to eval mode. (This also drops the gradients.)
  r.m->eval();
  // Any cached keys and values came from the old parameters.
  if (r.m->get_kv_cache_len()) {
    r.m->reset_cache();
  }

  return loss_value;
}

extern "C" {
MICROSOFT_QUANTUM_DECL int get_error(_In_ const uintw mid) {
  if (meta_error) {
    meta_error = 0;
    return 2;
  }

  if ((mid >= module_results.size()) || !module_results[mid]) {
    std::cout << "Invalid argument: module ID not found!" << std::endl;
    return 2;
  }

  const int module_error = module_results[mid]->error;
  module_results[mid]->error = 0;

  return module_error;
}

MICROSOFT_QUANTUM_DECL uintw load_module(_In_ const char *f) {
  META_LOCK_GUARD();

  bool is_success = true;
  ModulePtr m;
  try {
    // Model files are binary. (Text mode corrupts them on Windows.)
    std::ifstream i(f, std::ios::in | std::ios::binary);
    if (!i.is_open()) {
      throw std::invalid_argument(std::string("Can't open model file: ") + f);
    }
    m = Module::load(i);
    i.close();
    m->eval();
  } catch (const std::exception &ex) {
    std::cout << ex.what() << std::endl;
    is_success = false;
    meta_error = 1;
  }

  uintw id = 0U;
  if (is_success) {
    while ((id < module_results.size()) && module_results[id]) {
      ++id;
    }
    if (id == module_results.size()) {
      module_results.push_back(
          std::unique_ptr<ModuleResult>(new ModuleResult(m)));
    } else {
      module_results[id] = std::unique_ptr<ModuleResult>(new ModuleResult(m));
    }
  }

  return id;
}

MICROSOFT_QUANTUM_DECL void save_module(_In_ uintw mid, _In_ const char *f) {
  MODULE_LOCK_GUARD_VOID(mid);

  ModulePtr m;
  try {
    std::ofstream o(f, std::ios::out | std::ios::binary);
    if (!o.is_open()) {
      throw std::invalid_argument(std::string("Can't open model file: ") + f);
    }
    module_results[mid]->m->train();
    module_results[mid]->m->save(o);
    o.close();
    if (!o) {
      throw std::runtime_error(std::string("Can't write model file: ") + f);
    }
    // Loaded modules are otherwise always in evaluation mode, between calls.
    module_results[mid]->m->eval();
  } catch (const std::exception &ex) {
    std::cout << ex.what() << std::endl;
    meta_error = 1;
  }
}

MICROSOFT_QUANTUM_DECL void free_module(_In_ uintw mid) {
  {
    MODULE_LOCK_GUARD_VOID(mid);
    // lock_guard destructor runs here, unlocking before we destroy
  }
  META_LOCK_GUARD();
  if ((mid < module_results.size()) && module_results[mid]) {
    module_results[mid] = nullptr;
  }
}

MICROSOFT_QUANTUM_DECL void forward(_In_ uintw mid, _In_ uintw dtype,
                                    _In_ uintw n, _In_reads_(n) uintw *shape,
                                    _In_ double *d) {
  MODULE_LOCK_GUARD_VOID(mid);

  TensorPtr x;
  try {
    std::vector<tcapint> sh(n);
    std::vector<tcapint> st(n);
    tcapint stride = 1U;
    for (size_t i = 0U; i < n; ++i) {
      sh[i] = (tcapint)shape[i];
      st[i] = stride;
      stride *= sh[i];
    }

    tcapint max_index = 0U;
    for (size_t i = 0U; i < sh.size(); ++i) {
      max_index += (sh[i] - 1U) * st[i];
    }
    if (!sh.empty()) {
      ++max_index;
    }

    if (dtype == 1U) {
      std::vector<real1> v(max_index);
      for (size_t i = 0U; i < max_index; ++i) {
        v[i] = (real1)d[i];
      }
      x = std::make_shared<Tensor>(v, sh);
    } else {
      std::vector<complex> v(max_index);
      for (size_t i = 0U; i < max_index; ++i) {
        size_t j = i << 1U;
        v[i] = complex((real1)d[j], (real1)d[j + 1U]);
      }
      x = std::make_shared<Tensor>(v, sh);
    }
  } catch (const std::exception &ex) {
    std::cout << ex.what() << std::endl;
    meta_error = 2;
    return;
  }

  try {
    module_results[mid]->t =
        Tensor::contiguous(module_results[mid]->m->forward(x));
  } catch (const std::exception &ex) {
    std::cout << ex.what() << std::endl;
    module_results[mid]->error = 1;
  }
}

MICROSOFT_QUANTUM_DECL void forward_int(_In_ uintw mid, _In_ uintw dtype,
                                        _In_ uintw n,
                                        _In_reads_(n) uintw *shape,
                                        _In_ intw *d) {
  MODULE_LOCK_GUARD_VOID(mid);

  SymbolTensorPtr x;
  try {
    std::vector<tcapint> sh(n);
    std::vector<tcapint> st(n);
    tcapint stride = 1U;
    for (size_t i = 0U; i < n; ++i) {
      sh[i] = (tcapint)shape[i];
      st[i] = stride;
      stride *= sh[i];
    }

    tcapint max_index = 0U;
    for (size_t i = 0U; i < sh.size(); ++i) {
      max_index += (sh[i] - 1U) * st[i];
    }
    if (!sh.empty()) {
      ++max_index;
    }

    std::vector<symint> v(max_index);
    for (size_t i = 0U; i < max_index; ++i) {
      v[i] = (symint)d[i];
    }
    x = std::make_shared<SymbolTensor>(v, sh);
  } catch (const std::exception &ex) {
    std::cout << ex.what() << std::endl;
    meta_error = 2;
    return;
  }

  try {
    module_results[mid]->t =
        Tensor::contiguous(module_results[mid]->m->forward(x));
  } catch (const std::exception &ex) {
    std::cout << ex.what() << std::endl;
    module_results[mid]->error = 1;
  }
}

MICROSOFT_QUANTUM_DECL uintw get_result_index_count(_In_ uintw mid) {
  MODULE_LOCK_GUARD_INT(mid);

  const TensorPtr t = module_results[mid]->t;
  if (!t) {
    std::cout << "Invalid argument: module result tensor not found!"
              << std::endl;
    meta_error = 2;
    return 0U;
  }

  return (uintw)(t->shape.size());
}

MICROSOFT_QUANTUM_DECL void get_result_dims(_In_ uintw mid, uintw *shape,
                                            uintw *stride) {
  MODULE_LOCK_GUARD_VOID(mid);

  const TensorPtr t = module_results[mid]->t;
  if (!t) {
    std::cout << "Invalid argument: module result tensor not found!"
              << std::endl;
    meta_error = 2;
    return;
  }

  const size_t max_lcv = t->shape.size();
  for (size_t i = 0U; i < max_lcv; ++i) {
    shape[i] = t->shape[i];
    stride[i] = t->stride[i];
  }
}

MICROSOFT_QUANTUM_DECL uintw get_result_size(_In_ uintw mid) {
  MODULE_LOCK_GUARD_INT(mid);

  const TensorPtr t = module_results[mid]->t;
  if (!t) {
    std::cout << "Invalid argument: module result tensor not found!"
              << std::endl;
    meta_error = 2;
    return 0U;
  }

  return (uintw)(t->storage->size);
}

MICROSOFT_QUANTUM_DECL uintw get_result_offset(_In_ uintw mid) {
  MODULE_LOCK_GUARD_INT(mid);

  const TensorPtr t = module_results[mid]->t;
  if (!t) {
    std::cout << "Invalid argument: module result tensor not found!"
              << std::endl;
    meta_error = 2;
    return 0U;
  }

  return (uintw)(t->offset);
}

MICROSOFT_QUANTUM_DECL uintw get_result_type(_In_ uintw mid) {
  MODULE_LOCK_GUARD_INT(mid);

  const TensorPtr t = module_results[mid]->t;
  if (!t) {
    std::cout << "Invalid argument: module result tensor not found!"
              << std::endl;
    meta_error = 2;
    return 0U;
  }

  return (uintw)(t->storage->dtype);
}

MICROSOFT_QUANTUM_DECL void get_result(_In_ uintw mid, double *d) {
  MODULE_LOCK_GUARD_VOID(mid);

  const TensorPtr t = module_results[mid]->t;
  if (!t) {
    std::cout << "Invalid argument: module result tensor not found!"
              << std::endl;
    meta_error = 2;
    return;
  }

  const StoragePtr sp = t->storage->cpu();
  const size_t max_lcv = sp->size;
  if (sp->dtype == DType::COMPLEX) {
    ComplexStorage &s = *static_cast<ComplexStorage *>(sp.get());
    for (size_t i = 0U; i < max_lcv; ++i) {
      size_t j = i << 1U;
      const complex v = s[i];
      d[j] = (double)v.real();
      d[j + 1] = (double)v.imag();
    }
  } else if ((sp->dtype == DType::REAL) && !sp->is_sparse()) {
    const real1 *s = static_cast<CpuRealStorage *>(sp.get())->data.get();
    std::copy(s, s + max_lcv, d);
  } else {
    RealStorage &s = *static_cast<RealStorage *>(sp.get());
    for (size_t i = 0U; i < max_lcv; ++i) {
      d[i] = (double)s[i];
    }
  }
}

MICROSOFT_QUANTUM_DECL double
train_step(_In_ uintw mid, _In_ uintw n, _In_reads_(n) uintw *shape,
           _In_ intw *input_ids, _In_ uintw n_target,
           _In_reads_(n_target) intw *target_ids, _In_ double learning_rate) {
  MODULE_LOCK_GUARD_INT(mid);

  return train_step_impl(*(module_results[mid]), n, shape, input_ids, n_target,
                         target_ids,
                         [&](const std::vector<ParameterPtr> &params) {
                           sgd_step(params, real1(learning_rate));
                         });
}

MICROSOFT_QUANTUM_DECL double
train_step_adam(_In_ uintw mid, _In_ uintw n, _In_reads_(n) uintw *shape,
                _In_ intw *input_ids, _In_ uintw n_target,
                _In_reads_(n_target) intw *target_ids,
                _In_ double learning_rate) {
  MODULE_LOCK_GUARD_INT(mid);

  ModuleResult &r = *(module_results[mid]);
  return train_step_impl(r, n, shape, input_ids, n_target, target_ids,
                         [&](const std::vector<ParameterPtr> &params) {
                           if (!r.adam) {
                             r.adam = std::unique_ptr<Adam>(
                                 new Adam(real1(learning_rate)));
                             r.adam->register_parameters(params);
                           }
                           r.adam->lr = real1(learning_rate);
                           adam_step(*(r.adam), params);
                         });
}

/// Discard the Adam moments and step count, so the next Adam step starts fresh
MICROSOFT_QUANTUM_DECL void reset_adam(_In_ uintw mid) {
  MODULE_LOCK_GUARD_VOID(mid);
  module_results[mid]->adam = nullptr;
}

/// Reset KV cache
MICROSOFT_QUANTUM_DECL void reset_kv_cache(_In_ uintw mid) {
  MODULE_LOCK_GUARD_VOID(mid);
  module_results[mid]->error = 0;
  try {
    module_results[mid]->m->reset_cache();
  } catch (const std::exception &ex) {
    std::cout << ex.what() << std::endl;
    module_results[mid]->error = 1;
  }
}

/// Set max KV cache sequence length
MICROSOFT_QUANTUM_DECL void set_max_kv_seq_len(_In_ uintw mid, _In_ uintw m) {
  MODULE_LOCK_GUARD_VOID(mid);
  module_results[mid]->error = 0;
  try {
    module_results[mid]->m->set_max_kv_seq_len(m);
  } catch (const std::exception &ex) {
    std::cout << ex.what() << std::endl;
    module_results[mid]->error = 1;
  }
}

/// Choose how a quantized KV cache randomizes keys and values
MICROSOFT_QUANTUM_DECL void set_kv_rotation(_In_ uintw mid, _In_ uintw type,
                                            _In_ uintw seed) {
  MODULE_LOCK_GUARD_VOID(mid);
  module_results[mid]->error = 0;
  try {
    if (type > (uintw)HAAR_ROTATION) {
      throw std::invalid_argument("Unknown RotationType!");
    }
    module_results[mid]->m->set_kv_rotation((RotationType)type, seed);
  } catch (const std::exception &ex) {
    std::cout << ex.what() << std::endl;
    module_results[mid]->error = 1;
  }
}

/// Convert weights to 4 or 8 bits, or (for 0) back to full precision
MICROSOFT_QUANTUM_DECL uintw convert_weights(_In_ uintw mid, _In_ uintw bits,
                                             _In_ uintw type, _In_ uintw seed) {
  MODULE_LOCK_GUARD_INT(mid);
  ModuleResult &r = *(module_results[mid]);
  r.error = 0;
  uintw converted = 0U;
  try {
    WeightFormat f((bits > 8U) ? -1 : (int)bits,
                   (type > (uintw)HAAR_ROTATION) ? (RotationType)-1
                                                 : (RotationType)type,
                   seed);
    // These would refer to the old parameters.
    r.adam = nullptr;
    r.t = nullptr;
    r.m->reset_cache();
    r.m = Module::convert_weights(r.m, f);
    r.m->eval();
    converted = (uintw)f.converted;
  } catch (const std::exception &ex) {
    std::cout << ex.what() << std::endl;
    r.error = 1;
  }

  return converted;
}
}
