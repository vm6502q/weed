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

#include "modules/swiglu.hpp"

namespace Weed {
/**
 * Sparse mixture of experts, like in Qwen3-30B-A3B
 *
 * A router picks "top_k" of the experts for every token. Only those run, so
 * most of the weights are idle at any time.
 *
 * In training, an expert that gets no token has no gradient. (The router learns
 * from the weights of the experts that it picked.)
 */
struct MixtureOfExperts : public Module {
  tcapint hidden_size;
  tcapint top_k;
  // Rescale the weights of the chosen experts to a sum of 1
  bool is_normalized;
  LinearPtr router; // (hidden_size, number of experts)
  std::vector<SwiGLUPtr> experts;

  // Optional: one more expert that every token uses (like for Qwen3.5), times
  // the sigmoid of its own gate, (hidden_size, 1)
  SwiGLUPtr shared_expert;
  LinearPtr shared_gate;

  std::vector<ParameterPtr> param_vector;

  MixtureOfExperts() : Module(MIXTURE_OF_EXPERTS_T) {}
  MixtureOfExperts(const tcapint &hidden_size_,
                   const tcapint &intermediate_size, const tcapint &num_experts,
                   const tcapint &top_k_, const bool &is_normalized_ = true)
      : Module(MIXTURE_OF_EXPERTS_T), hidden_size(hidden_size_), top_k(top_k_),
        is_normalized(is_normalized_),
        router(std::make_shared<Linear>(hidden_size_, num_experts, false)) {
    for (tcapint i = 0U; i < num_experts; ++i) {
      experts.push_back(
          std::make_shared<SwiGLU>(hidden_size_, intermediate_size));
    }
    _register();
  }

  /**
   * Set (or, with null pointers, remove) the expert that every token uses
   */
  void set_shared_expert(SwiGLUPtr e, LinearPtr gate) {
    if (!e != !gate) {
      throw std::invalid_argument("MixtureOfExperts needs both a shared expert "
                                  "and its gate, or neither!");
    }
    shared_expert = e;
    shared_gate = gate;
    mtype = e ? MIXTURE_OF_EXPERTS_SHARED_T : MIXTURE_OF_EXPERTS_T;
    _register();
  }

  /**
   * (Re-)collect the parameters, and prepare the experts, after any of them is
   * replaced
   */
  void _register();

  std::vector<ParameterPtr> parameters() override { return param_vector; }

  void train() override;
  void eval() override;
  void migrate_cpu() override;
  void migrate_gpu() override;

  void convert_weights(WeightFormat &f) override {
    // (The router is tiny, and it decides everything else, so it keeps full
    // precision.)
    for (const SwiGLUPtr &e : experts) {
      e->convert_weights(f);
    }
    if (shared_expert) {
      shared_expert->convert_weights(f);
    }
    _register();
  }

  TensorPtr forward(const TensorPtr x) override;

  void save(std::ostream &os) const override;

private:
  // For each expert, the rows of the input that it gets, and their weights
  typedef std::vector<std::vector<std::pair<tcapint, real1>>> Jobs;
  TensorPtr forward_train(const TensorPtr &x, const Jobs &jobs);
};
typedef std::shared_ptr<MixtureOfExperts> MixtureOfExpertsPtr;
} // namespace Weed
