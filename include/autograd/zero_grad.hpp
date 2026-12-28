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
 * Zeros gradients on specified specified params (between learning cycles of
 * back-propagation and optimization)
 */
inline void zero_grad(const std::vector<ParameterPtr> &params) {
  for (auto p : params) {
    if (p->grad) {
      p->grad->storage->FillZeros();
    }
  }
}
} // namespace Weed
