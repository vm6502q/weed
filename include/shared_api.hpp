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
#include "stddef.h"

#if defined(_WIN32) && !defined(__CYGWIN__)
#define MICROSOFT_QUANTUM_DECL __declspec(dllexport)
#define MICROSOFT_QUANTUM_DECL_IMPORT __declspec(dllimport)
#else
#define MICROSOFT_QUANTUM_DECL
#define MICROSOFT_QUANTUM_DECL_IMPORT
#endif

// SAL only defined in windows.
#ifndef _In_
#define _In_
#define _In_reads_(n)
#endif

typedef unsigned long long uintw;
typedef long long intw;

extern "C" {
// non-quantum
MICROSOFT_QUANTUM_DECL int get_error(_In_ const uintw mid);
MICROSOFT_QUANTUM_DECL uintw load_module(_In_ const char *f);
MICROSOFT_QUANTUM_DECL void save_module(_In_ uintw mid, _In_ const char *f);
MICROSOFT_QUANTUM_DECL void free_module(_In_ uintw mid);
MICROSOFT_QUANTUM_DECL void forward(_In_ uintw mid, _In_ uintw dtype,
                                    _In_ uintw n, _In_reads_(n) uintw *shape,
                                    _In_ double *d);
MICROSOFT_QUANTUM_DECL void forward_int(_In_ uintw mid, _In_ uintw dtype,
                                        _In_ uintw n,
                                        _In_reads_(n) uintw *shape,
                                        _In_ intw *d);
MICROSOFT_QUANTUM_DECL uintw get_result_index_count(_In_ uintw mid);
MICROSOFT_QUANTUM_DECL void get_result_dims(_In_ uintw mid, uintw *shape,
                                            uintw *stride);
MICROSOFT_QUANTUM_DECL uintw get_result_size(_In_ uintw mid);
MICROSOFT_QUANTUM_DECL uintw get_result_offset(_In_ uintw mid);
MICROSOFT_QUANTUM_DECL uintw get_result_type(_In_ uintw mid);
MICROSOFT_QUANTUM_DECL void get_result(_In_ uintw mid, double *d);
MICROSOFT_QUANTUM_DECL double
train_step(_In_ uintw mid, _In_ uintw n, _In_reads_(n) uintw *shape,
           _In_ intw *input_ids, _In_ uintw n_target,
           _In_reads_(n_target) intw *target_ids, _In_ double learning_rate);
MICROSOFT_QUANTUM_DECL double
train_step_adam(_In_ uintw mid, _In_ uintw n, _In_reads_(n) uintw *shape,
                _In_ intw *input_ids, _In_ uintw n_target,
                _In_reads_(n_target) intw *target_ids,
                _In_ double learning_rate);
MICROSOFT_QUANTUM_DECL void reset_adam(_In_ uintw mid);
MICROSOFT_QUANTUM_DECL void reset_kv_cache(_In_ uintw mid);
MICROSOFT_QUANTUM_DECL void set_max_kv_seq_len(_In_ uintw mid, _In_ uintw m);
/**
 * Choose how a quantized KV cache randomizes keys and values: 0 for not at all,
 * 1 for seeded, random unitaries (default), 2 for random signs and a Hadamard
 * transform, and 3 for Haar-random, local unitaries (see RotationType)
 */
MICROSOFT_QUANTUM_DECL void set_kv_rotation(_In_ uintw mid, _In_ uintw type,
                                            _In_ uintw seed);
/**
 * Convert the weights of every linear layer, in place: to 4 or 8 bits, or (with
 * 0 for "bits") back to full precision, as training needs. "type" and "seed"
 * randomize the weights before they are quantized (see set_kv_rotation()).
 * Returns the count of matrices that changed.
 */
MICROSOFT_QUANTUM_DECL uintw convert_weights(_In_ uintw mid, _In_ uintw bits,
                                             _In_ uintw type, _In_ uintw seed);
}
