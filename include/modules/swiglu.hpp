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

#include "modules/linear.hpp"
#include "ops/dense.hpp"
#include "ops/dense_grad.hpp"

namespace Weed {
/**
 * "Swish-GLU" activation function (contributed by Anthropic Claude)
 */
struct SwiGLU : public Module {
  tcapint hidden_size;
  tcapint intermediate_size;
  LinearPtr gate_proj;
  LinearPtr up_proj;
  LinearPtr down_proj;

  std::vector<ParameterPtr> param_vector;

  SwiGLU() : Module(SWIGLU_T) {}
  SwiGLU(const tcapint &hidden_size_, const tcapint &intermediate_size_)
      : Module(SWIGLU_T), hidden_size(hidden_size_),
        intermediate_size(intermediate_size_) {
    gate_proj = std::make_shared<Linear>(hidden_size, intermediate_size, false);
    up_proj = std::make_shared<Linear>(hidden_size, intermediate_size, false);
    down_proj = std::make_shared<Linear>(intermediate_size, hidden_size, false);
    _register_params();
  }

  void _register_params() {
    param_vector.clear();
    auto g = gate_proj->parameters();
    auto u = up_proj->parameters();
    auto d = down_proj->parameters();
    param_vector.insert(param_vector.end(), g.begin(), g.end());
    param_vector.insert(param_vector.end(), u.begin(), u.end());
    param_vector.insert(param_vector.end(), d.begin(), d.end());
  }

  std::vector<ParameterPtr> parameters() override { return param_vector; }

  void train() override {
    gate_proj->train();
    up_proj->train();
    down_proj->train();
  }
  void eval() override {
    gate_proj->eval();
    up_proj->eval();
    down_proj->eval();
  }

  void migrate_cpu() override {
    gate_proj->migrate_cpu();
    up_proj->migrate_cpu();
    down_proj->migrate_cpu();
  }
  void migrate_gpu() override {
    gate_proj->migrate_gpu();
    up_proj->migrate_gpu();
    down_proj->migrate_gpu();
  }

  void convert_weights(WeightFormat &f) override {
    convert_linear(gate_proj, f);
    convert_linear(up_proj, f);
    convert_linear(down_proj, f);
    _register_params();
  }

  TensorPtr forward(const TensorPtr x) override {
    const std::vector<TensorPtr> h =
        Linear::forward_many(x, {gate_proj, up_proj});
    const TensorPtr gate = h[0U];
    const TensorPtr up = h[1U];
    const real1 *g = dense_data(gate);
    const real1 *u = dense_data(up);
    if (g && u) {
      std::vector<real1> a(up->get_broadcast_size());
      for (size_t i = 0U; i < a.size(); ++i) {
        a[i] = g[i] * u[i];
      }
      dense_gate(a.data(), g, a.size());

      return down_proj->forward(
          std::make_shared<Tensor>(a, up->shape, false, DeviceTag::CPU));
    }

    if ((gate->storage->dtype == DType::REAL) &&
        (up->storage->dtype == DType::REAL)) {
      const std::vector<real1> gv = to_heap(gate);
      const std::vector<real1> uv = to_heap(up);
      std::vector<real1> a(gv.size());
      for (size_t i = 0U; i < a.size(); ++i) {
        a[i] = gv[i] * uv[i];
      }
      dense_gate(a.data(), gv.data(), a.size());

      return down_proj->forward(dense_result(
          a, up->shape, {gate, up},
          [gv, uv](const std::vector<real1> &dy,
                   const std::vector<real1 *> &dx) {
            for (size_t i = 0U; i < dy.size(); ++i) {
              if (dx[0U]) {
                dx[0U][i] += dy[i] * uv[i] * dense_silu_slope(gv[i]);
              }
              if (dx[1U]) {
                dx[1U][i] += dy[i] * gv[i] * dense_sigmoid(gv[i]);
              }
            }
          }));
    }

    // SiLU(gate) * up
    TensorPtr activated = gate * Tensor::sigmoid(gate) * up;
    return down_proj->forward(activated);
  }

  void save(std::ostream &os) const override;
};
typedef std::shared_ptr<SwiGLU> SwiGLUPtr;
} // namespace Weed
