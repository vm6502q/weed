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

#include "tensors/tensor.hpp"

#include <functional>

namespace Weed {
/**
 * Some steps of language models are much faster as one plain loop than as many
 * operations on whole tensors. These are the tools to train them anyway: the
 * loop comes with a second one, for its gradients.
 */

/**
 * Add to the gradient of every input, given the gradient of the output. Both
 * are in column-major order. (The pointer is null for an input that needs no
 * gradient.)
 */
typedef std::function<void(const std::vector<real1> &dy,
                           const std::vector<real1 *> &dx)>
    DenseBackward;

/**
 * Put the result of a loop over (real) inputs in the autograd graph
 */
TensorPtr dense_result(const std::vector<real1> &values,
                       const std::vector<tcapint> &shape,
                       const std::vector<TensorPtr> &inputs,
                       const DenseBackward &backward);

/**
 * dense_rms_norm() for each of several equal parts of the last index
 */
TensorPtr dense_rms_norm_result(const TensorPtr &x, const TensorPtr &weight,
                                const tcapint &parts, const real1_f &eps);

/**
 * -mean(log(softmax(logits)[t, targets[t]])), over T rows of [1, T, V]
 */
TensorPtr dense_cross_entropy(const TensorPtr &logits,
                              const std::vector<symint> &targets);

/**
 * p -= rate * grad
 *
 * This only works for tensors that are stored in general heap with no gaps.
 * Otherwise, it changes nothing, and returns false.
 */
bool dense_sgd(const TensorPtr &p, const TensorPtr &grad, const real1 &rate);
/**
 * The same for a step of Adam. (c1 and c2 are the bias corrections of m and v.)
 */
bool dense_adam(const TensorPtr &p, const TensorPtr &grad, const TensorPtr &m,
                const TensorPtr &v, const real1 &rate, const real1 &beta1,
                const real1 &beta2, const real1 &c1, const real1 &c2,
                const real1 &eps);

/**
 * 1 / (1 + exp(-x))
 */
inline real1 dense_sigmoid(const real1 &x) {
  return ONE_R1 / (ONE_R1 + (real1)std::exp(-x));
}
/**
 * The derivative of x / (1 + exp(-x))
 */
inline real1 dense_silu_slope(const real1 &x) {
  const real1 s = dense_sigmoid(x);

  return s * (ONE_R1 + x * (ONE_R1 - s));
}
} // namespace Weed
