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

#include "ops/dense_grad.hpp"
#include "ops/in_place.hpp"
#include "tensors/parameter.hpp"

#include <unordered_map>

namespace Weed {
/**
 * Model moments of Adam optimizer
 */
struct AdamState {
  TensorPtr m; // first moment
  TensorPtr v; // second moment
};

/**
 * Adam optimizer
 */
struct Adam {
  real1 lr;
  real1 beta1;
  real1 beta2;
  real1 eps;
  uint64_t t;

  std::unordered_map<ParameterPtr, AdamState> state;

  Adam(real1 l, real1 b1 = ADAM_BETA1_DEFAULT, real1 b2 = ADAM_BETA2_DEFAULT,
       real1 e = ADAM_EPSILON_DEFAULT)
      : lr(l), beta1(b1), beta2(b2), eps(e), t(0U) {}

  /**
   * Register a parameter with this optimizer
   */
  void register_parameter(ParameterPtr p) {
    // (See sgd_step(): after a forward pass, a parameter might still have its
    // broadcast shape, but the moments need the shape that it is stored with.)
    p->reset_broadcast();
    AdamState s;
    s.m = Tensor::allocate_like(*(p.get()), p->storage->dtype, false,
                                p->storage->is_sparse());
    s.v = Tensor::allocate_like(*(p.get()), p->storage->dtype, false,
                                p->storage->is_sparse());

    s.m->storage->FillZeros();
    s.v->storage->FillZeros();

    state[p] = s;
  }

  /**
   * Register a vector of parameters with this optimizer
   */
  void register_parameters(const std::vector<ParameterPtr> &pv) {
    for (const ParameterPtr &p : pv) {
      register_parameter(p);
    }
  }
};

inline void adam_step(Adam &opt, const std::vector<ParameterPtr> &params) {
  opt.t += 1;

  const real1 bias_correction1 =
      (real1)(ONE_R1 - std::pow((real1_s)opt.beta1, (real1_s)opt.t));
  const real1 bias_correction2 =
      (real1)(ONE_R1 - std::pow((real1_s)opt.beta2, (real1_s)opt.t));

  for (auto &p : params) {
    const auto it = opt.state.find(p);
    if (it == opt.state.end()) {
      throw std::invalid_argument("Parameter passed to adam_step that was not "
                                  "registered with optimizer!");
    }
    AdamState &s = it->second;
    TensorPtr g = p->grad;
    if (!g) {
      // (See sgd_step(): this step didn't use the parameter.)
      continue;
    }
    p->reset_broadcast();
    if (dense_adam(p, g, s.m, s.v, opt.lr, opt.beta1, opt.beta2,
                   bias_correction1, bias_correction2, opt.eps)) {
      continue;
    }

    // m = beta1 * m + (1 - beta1) * g
    s.m = opt.beta1 * s.m + (ONE_R1 - opt.beta1) * g;

    // v = beta2 * v + (1 - beta2) * g * g
    s.v = opt.beta2 * s.v + (ONE_R1 - opt.beta2) * g * g;
    // i.e., v += (1-beta2) * (g ⊙ g)

    // Compute bias-corrected step
    // tmp = m / bias_correction1
    // tmp2 = v / bias_correction2
    // p -= lr * tmp / (sqrt(tmp2) + eps)
    TensorPtr tmp = opt.lr * s.m /
                    (bias_correction1 *
                     (((s.v / bias_correction2) ^ ((real1)0.5)) + opt.eps));

    // (See sgd_step(): a broadcast parameter must be updated only once.)
    p->reset_broadcast();
    p->match_shape(tmp);
    tmp->match_shape(p);
    // (As in sgd_step(): the step and the parameter might be on different
    // devices.)
    const DeviceTag dtag = Tensor::get_dtag_by_presidence({p, tmp});
    tmp = tmp->cast(dtag);
    p->cast_in_place(dtag);
    Weed::sub_in_place(*(p.get()), *(tmp.get()));
  }
}
} // namespace Weed
