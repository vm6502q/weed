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

#include "config.h"

namespace Weed {
/**
 * Module types for serialization
 */
enum ModuleType {
  NONE_MODULE_TYPE = 0,
  SEQUENTIAL_T = 1,
  LINEAR_T = 2,
  RELU_T = 3,
  SIGMOID_T = 4,
  TANH_T = 5,
  DROPOUT_T = 6,
  LAYERNORM_T = 7,
  EMBEDDING_T = 8,
  GRU_T = 9,
  LSTM_T = 10,
  MIGRATE_CPU_T = 11,
  MIGRATE_GPU_T = 12,
  SOFTMAX_T = 13,
  LOGSOFTMAX_T = 14,
  QRACK_NEURON_T = 15,
  QRACK_NEURON_LAYER_T = 16,
  MULTIHEAD_ATTENTION_T = 17,
  TRANSFORMER_ENCODER_LAYER_T = 18,
  GELU_T = 19,
  MEAN_T = 20,
  MIN_T = 21,
  MAX_T = 22,
  RESHAPE_T = 23,
  VARIANCE_T = 24,
  STDDEV_T = 25,
  POSITIONAL_ENCODING_T = 26,
  MEAN_CENTER_T = 27,
  FLATTEN_T = 28,
  LEARNED_POSITIONAL_ENCODING_T = 29,
  RMS_NORM_T = 30,
  ROPE_T = 31,
  SWIGLU_T = 32,
  QWEN_DECODER_LAYER_T = 33,
  // MULTIHEAD_ATTENTION_T, followed by its query and key norms (like Qwen3)
  MULTIHEAD_ATTENTION_QK_NORM_T = 34,
  QUANTIZED_LINEAR_T = 35,
  MIXTURE_OF_EXPERTS_T = 36,
  GATED_DELTA_NET_T = 37,
  MULTIHEAD_ATTENTION_GATED_T = 38,
  PARTIAL_ROPE_T = 39,
  MIXTURE_OF_EXPERTS_SHARED_T = 40,
  // MULTIHEAD_ATTENTION_GATED_T, followed by its token indexer (like Qwen4)
  MULTIHEAD_ATTENTION_INDEXED_T = 41,
  HYPER_CONNECTION_T = 42,
  HYPER_DECODER_LAYER_T = 43,
  NGRAM_LAYER_T = 44,
  // GATED_DELTA_NET_T, with sigmoid in place of SiLU for its output gate
  GATED_DELTA_NET_SIGMOID_T = 45
};
} // namespace Weed
