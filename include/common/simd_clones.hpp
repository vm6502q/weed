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

// Let the compiler use wide vector instructions where the CPU has them, without
// needing them everywhere.
#if defined(__x86_64__) && defined(__linux__) && defined(__GLIBC__) &&         \
    defined(__GNUC__) && !defined(__clang__) && !defined(__ANDROID__)
#define WEED_SIMD_CLONES                                                       \
  __attribute__((target_clones("avx512f", "arch=haswell", "default")))
#else
#define WEED_SIMD_CLONES
#endif
