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

#include "common/serializer.hpp"
#include "modules/module.hpp"
#include "ops/dense.hpp"
#include "ops/dense_grad.hpp"

namespace Weed {
/**
 * Root-mean-square norm
 */
struct RMSNorm : public Module {
  /**
   * Added to the mean square (as in every Qwen model so far)
   */
  static constexpr real1_f EPS = (real1_f)1e-6f;

  symint axis;
  tcapint hidden_size;
  ParameterPtr weight;

  RMSNorm() : Module(RMS_NORM_T) {}
  RMSNorm(const tcapint &hidden_size_, const symint &axis_ = -1)
      : Module(RMS_NORM_T), axis(axis_), hidden_size(hidden_size_) {
    weight = std::make_shared<Parameter>(std::vector<tcapint>{hidden_size},
                                         std::vector<tcapint>{1U}, false);
    weight->storage->FillOnes();
  }
  std::vector<ParameterPtr> parameters() override { return {weight}; }
  /**
   * Copy the weight to general heap
   *
   * (Tensor arithmetic can leave the shape of the parameter broadcast, so this
   * goes by its storage.)
   */
  std::vector<real1> get_weight() const {
    const TensorPtr w = std::make_shared<Tensor>(*weight);
    w->shape = {hidden_size};
    w->stride = {1U};

    return to_heap(w);
  }
  TensorPtr forward(const TensorPtr x) override {
    const symint last = (symint)(x->shape.size()) - 1;
    if (((axis == -1) || (axis == last)) &&
        (x->storage->dtype == DType::REAL) &&
        (x->shape.back() == hidden_size)) {
      if (x->requires_grad || weight->requires_grad) {
        weight->reset_broadcast();

        return dense_rms_norm_result(x, weight, 1U, real1_f(EPS));
      }
      const real1 *data = dense_data(x);
      if (data) {
        const std::vector<real1> w = get_weight();
        std::vector<real1> out(x->get_broadcast_size());
        dense_rms_norm(data, w.data(), out.size() / hidden_size, hidden_size,
                       real1_f(EPS), out.data());

        return std::make_shared<Tensor>(out, x->shape, false, DeviceTag::CPU);
      }
    }

    return (x / ((Tensor::mean(x * x, axis) + real1_f(EPS)) ^ real1_f(0.5f))) *
           weight;
  }
  void migrate_cpu() override { weight->storage = weight->storage->cpu(); }
  void migrate_gpu() override { weight->storage = weight->storage->gpu(); }
  void save(std::ostream &os) const override {
    Module::save(os);
    Serializer::write_symint(os, axis);
    Serializer::write_tcapint(os, hidden_size);
    weight->save(os);
  }
};
typedef std::shared_ptr<RMSNorm> RMSNormPtr;
} // namespace Weed
