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

namespace Weed {
/**
 * Fast paths for inference on dense, real tensors in general heap
 *
 * (The general Tensor arithmetic looks up every element by index, in storage of
 * any kind, and records gradients. For the small steps between the matrix
 * products of a language model, that can take longer than the products.)
 */

/**
 * The elements of a tensor, in column-major order with no gaps, if it is stored
 * like that in general heap and needs no gradient. Otherwise, null.
 */
real1 *dense_data(const TensorPtr &x);

/**
 * Copy the elements of any real tensor to general heap, in column-major order.
 */
std::vector<real1> to_heap(const TensorPtr &x);

/**
 * x + y, for the same shape
 */
TensorPtr dense_add(const TensorPtr &x, const TensorPtr &y);

/**
 * Divide each row of "data", [rows, d] in column-major order, by its root mean
 * square, and multiply it by the weights.
 */
void dense_rms_norm(const real1 *data, const real1 *weight, const tcapint &rows,
                    const tcapint &d, const real1_f &eps, real1 *out);

/**
 * x *= 1 / (1 + exp(-gate)), for n elements
 */
void dense_gate(real1 *x, const real1 *gate, const size_t &n);

/**
 * x = 1 / (1 + exp(-x)), for n elements
 */
void dense_sigmoid(real1 *x, const size_t &n);

/**
 * Inner product
 */
real1 dense_dot(const real1 *x, const real1 *y, const size_t &n);

/**
 * y += a * x
 */
void dense_axpy(const real1 &a, const real1 *x, real1 *y, const size_t &n);
} // namespace Weed
