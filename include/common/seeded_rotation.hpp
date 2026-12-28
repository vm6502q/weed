//////////////////////////////////////////////////////////////////////////////////////
//
// (C) Daniel Strano and the Qrack contributors 2026. All rights reserved.
//
// Weed is for minimalist AI/ML inference and backprogation in the style of
// Qrack.
//
// Quantization based on TurboQuant (Zandieh et al., arXiv:2504.19874), with
// the seeded unitary randomization of Qrack (Dan Strano and Anthropic Claude).
//
// Licensed under the GNU Lesser General Public License V3.
// See LICENSE.md in the project root or
// https://www.gnu.org/licenses/lgpl-3.0.en.html for details.

#pragma once

#include "weed_types.hpp"

#include <random>
#include <vector>

namespace Weed {
/**
 * How to randomize vectors before they are quantized
 *
 * (Every kind is stored as nothing but a seed.)
 */
enum RotationType {
  /**
   * Leave them as they are (for comparison)
   */
  NO_ROTATION = 0,
  /**
   * Read each pair of values as a complex amplitude, so a block of 2^(n+1)
   * values is a state of n qubits. Apply a random phase to every amplitude, and
   * then a different random unitary to each qubit, with matrix elements that
   * all have the same magnitude. (So, one large value is always spread evenly
   * over its whole block.)
   */
  UNITARY_ROTATION = 1,
  /**
   * Flip random signs, and apply a Hadamard transform (as is common for
   * TurboQuant and its relatives)
   */
  HADAMARD_ROTATION = 2,
  /**
   * Like UNITARY_ROTATION, but with no phases first, and with a Haar-random
   * (3-parameter) unitary for each qubit. (These can be close to diagonal, and
   * then a large value stays concentrated, so the error depends on the seed.)
   */
  HAAR_ROTATION = 3
};

/**
 * A random orthogonal transformation of blocks of real values, which is fully
 * given by a seed, so nothing else has to be stored to invert it. It takes
 * O(n log(n)) operations for each block of n values.
 *
 * The random parameters are taken from the raw output of std::mt19937_64, which
 * is exactly specified by the C++ standard. (The standard distributions, like
 * std::normal_distribution, are not: they can differ between compilers, and
 * then a seed would not mean the same transformation everywhere.)
 */
struct SeededRotation {
  RotationType type;
  size_t block; // values in a block; a power of 2
  // For Hadamard: one sign for each value. For UNITARY_ROTATION: one phase for
  // each amplitude (real, then imaginary).
  std::vector<real1_f> diagonal;
  // For unitaries: 8 values for each qubit (2x2, row-major, real then
  // imaginary)
  std::vector<real1_f> gates;

  SeededRotation() : type(NO_ROTATION), block(1U) {}
  SeededRotation(const RotationType &t, const uint64_t &seed, const size_t &b)
      : type(t), block(b) {
    if (!b || (b & (b - 1U))) {
      throw std::invalid_argument(
          "SeededRotation block size must be a power of 2!");
    }
    if ((t < NO_ROTATION) || (t > HAAR_ROTATION)) {
      throw std::invalid_argument("Unknown RotationType!");
    }

    std::mt19937_64 rng(seed);
    // In [0, 1), with 53 random bits
    auto uniform = [&rng]() {
      return (double)(rng() >> 11U) / (double)(1ULL << 53U);
    };

    if (type == HADAMARD_ROTATION) {
      for (size_t i = 0U; i < block; ++i) {
        diagonal.push_back((rng() >> 63U) ? -1.0f : 1.0f);
      }
    } else if (type != NO_ROTATION) {
      const double two_pi = 6.283185307179586476925;
      if (type == UNITARY_ROTATION) {
        for (size_t i = 0U; i < block; i += 2U) {
          const double angle = two_pi * uniform();
          diagonal.push_back((real1_f)std::cos(angle));
          diagonal.push_back((real1_f)std::sin(angle));
        }
      }
      for (size_t s = 2U; s < block; s <<= 1U) {
        // The Haar measure is uniform in sin^2(theta / 2), phi and lambda.
        const double p = (type == HAAR_ROTATION) ? uniform() : 0.5;
        const double phi = two_pi * uniform();
        const double lambda = two_pi * uniform();
        const double c = std::sqrt(1.0 - p);
        const double n = std::sqrt(p);
        const double u[8U] = {c,
                              0.0,
                              -n * std::cos(lambda),
                              -n * std::sin(lambda),
                              n * std::cos(phi),
                              n * std::sin(phi),
                              c * std::cos(phi + lambda),
                              c * std::sin(phi + lambda)};
        for (size_t i = 0U; i < 8U; ++i) {
          gates.push_back((real1_f)u[i]);
        }
      }
    }
  }

  /**
   * Transform "count" values, in place. ("count" must be a multiple of the
   * block size.)
   */
  void apply(real1 *v, const size_t &count) const { run(v, count, false); }
  /**
   * Undo apply()
   */
  void apply_inverse(real1 *v, const size_t &count) const {
    run(v, count, true);
  }

private:
  void run(real1 *v, const size_t &count, const bool &inverse) const {
    if (type == NO_ROTATION) {
      return;
    }
    for (size_t b = 0U; b < count; b += block) {
      if (type == HADAMARD_ROTATION) {
        hadamard(v + b, inverse);
      } else {
        unitary(v + b, inverse);
      }
    }
  }

  void hadamard(real1 *v, const bool &inverse) const {
    if (!inverse) {
      for (size_t i = 0U; i < block; ++i) {
        v[i] *= (real1)diagonal[i];
      }
    }
    for (size_t s = 1U; s < block; s <<= 1U) {
      for (size_t i = 0U; i < block; i += (s << 1U)) {
        for (size_t j = i; j < (i + s); ++j) {
          const real1 x = v[j];
          const real1 y = v[j + s];
          v[j] = x + y;
          v[j + s] = x - y;
        }
      }
    }
    const real1 nrm = (real1)std::sqrt(1.0 / (double)block);
    for (size_t i = 0U; i < block; ++i) {
      v[i] *= inverse ? (nrm * (real1)diagonal[i]) : nrm;
    }
  }

  void unitary(real1 *v, const bool &inverse) const {
    if (!inverse) {
      phases(v, ONE_R1);
    }
    const real1_f *u = gates.data();
    // (The gates act on different qubits, so their order doesn't matter.)
    for (size_t s = 2U; s < block; s <<= 1U) {
      // Element (0, 0) is always real.
      const real1 ar = (real1)u[0U];
      real1 br = (real1)u[2U], bi = (real1)u[3U];
      real1 cr = (real1)u[4U], ci = (real1)u[5U];
      real1 dr = (real1)u[6U], di = (real1)u[7U];
      if (inverse) {
        // Conjugate transpose
        std::swap(br, cr);
        std::swap(bi, ci);
        bi = -bi;
        ci = -ci;
        di = -di;
      }
      for (size_t i = 0U; i < block; i += (s << 1U)) {
        for (size_t j = i; j < (i + s); j += 2U) {
          const real1 xr = v[j], xi = v[j + 1U];
          const real1 yr = v[j + s], yi = v[j + s + 1U];
          v[j] = ar * xr + br * yr - bi * yi;
          v[j + 1U] = ar * xi + br * yi + bi * yr;
          v[j + s] = cr * xr - ci * xi + dr * yr - di * yi;
          v[j + s + 1U] = cr * xi + ci * xr + dr * yi + di * yr;
        }
      }
      u += 8U;
    }
    if (inverse) {
      phases(v, -ONE_R1);
    }
  }

  void phases(real1 *v, const real1 &sign) const {
    for (size_t i = 0U; i < diagonal.size(); i += 2U) {
      const real1 c = (real1)diagonal[i];
      const real1 s = sign * (real1)diagonal[i + 1U];
      const real1 x = v[i], y = v[i + 1U];
      v[i] = c * x - s * y;
      v[i + 1U] = s * x + c * y;
    }
  }
};
} // namespace Weed
