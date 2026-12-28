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

namespace Weed {
/**
 * Learned residual connection between several parallel streams (like for
 * Qwen4)
 *
 * In place of one hidden state, a model has "streams" of them, one after the
 * other in the last index. The input of each layer is a mixture of all streams,
 * with a weight for every feature. The output is added to every stream, with a
 * weight for each.
 */
struct HyperConnection : public Module {
  tcapint d_model;
  tcapint streams;
  real1_f eps;
  ParameterPtr norm; // RMS norm of each stream: [streams * d_model]
  LinearPtr W_down;  // from all streams to a low rank
  LinearPtr W_up;
  // From all streams to one weight for each. (This is null at the end of the
  // model, where nothing is added anymore.)
  LinearPtr W_inject;

  HyperConnection() : Module(HYPER_CONNECTION_T) {}
  HyperConnection(const tcapint &d_model_, const tcapint &streams_,
                  const tcapint &rank, const bool &is_injecting = true,
                  const real1_f &eps_ = 1e-6f);

  std::vector<ParameterPtr> parameters() override;
  void convert_weights(WeightFormat &f) override;
  void check() const;
  void migrate_cpu() override {
    W_down->migrate_cpu();
    W_up->migrate_cpu();
  }
  void migrate_gpu() override {
    W_down->migrate_gpu();
    W_up->migrate_gpu();
  }

  /**
   * Mix the streams, x, [rows, streams * d_model] in column-major order
   *
   * Returns [rows, d_model]. If "inject" isn't null, it is set to the weights
   * for add_to(), [streams, rows].
   */
  std::vector<real1> mix(const std::vector<real1> &x, const tcapint &rows,
                         std::vector<real1> *inject) const;
  /**
   * Add the output of a layer, y, [rows, d_model], to all streams of x
   */
  void add_to(std::vector<real1> &x, const std::vector<real1> &y,
              const std::vector<real1> &inject, const tcapint &rows) const;

  /**
   * mix(), with gradients: from [batch, tokens, streams * d_model] to [batch,
   * tokens, d_model]
   *
   * If "inject" isn't null, it is set to the input for add_result().
   */
  TensorPtr mix_result(const TensorPtr &x, TensorPtr *inject) const;
  /**
   * add_to(), with gradients
   */
  TensorPtr add_result(const TensorPtr &x, const TensorPtr &y,
                       const TensorPtr &inject) const;

  /**
   * [batch, tokens, streams * d_model] to [batch, tokens, d_model]
   */
  TensorPtr forward(const TensorPtr x) override;

  void save(std::ostream &os) const override;
  /**
   * Load all that follows the module type
   */
  static std::shared_ptr<HyperConnection> load_hyper(std::istream &is);
};
typedef std::shared_ptr<HyperConnection> HyperConnectionPtr;
} // namespace Weed
