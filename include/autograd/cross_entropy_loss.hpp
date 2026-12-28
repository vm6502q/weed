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
#include "ops/embedding.hpp"
#include "storage/all_storage.hpp"
#include "tensors/tensor.hpp"

namespace Weed {
/**
 * Cross-entropy loss (-mean(logsoftmax(logits)[range(T), targets]))
 */
static TensorPtr cross_entropy_loss(TensorPtr logits, SymbolTensorPtr targets) {
  // logits: [1, seq_len, vocab_size]
  if (logits->storage->dtype == DType::REAL) {
    const SymbolTensorPtr tc = targets->cast(DeviceTag::CPU);
    const IntStorage &ids = *static_cast<IntStorage *>(tc->storage.get());
    std::vector<symint> t(tc->get_broadcast_size());
    for (size_t i = 0U; i < t.size(); ++i) {
      t[i] = ids[tc->get_storage_index(i)];
    }

    return dense_cross_entropy(logits, t);
  }

  const symint T = logits->shape[1];
  const symint V = logits->shape[2];

  TensorPtr lsm = Tensor::logsoftmax(logits, -1);
  lsm = Tensor::reshape(lsm, {T, V});

  TensorPtr oh = Tensor::one_hot(targets, (tcapint)V); // sparse [T, vocab_size]
  TensorPtr selected = lsm * oh;                 // [T, vocab_size], sparse
  TensorPtr gathered = Tensor::sum(selected, 1); // [T, 1]

  return Tensor::mean(gathered) * real1(-1.0f);
}
} // namespace Weed
