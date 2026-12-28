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

#include "common/seeded_rotation.hpp"
#include "modules/linear.hpp"
#if ENABLE_GPU
#include "devices/gpu_device.hpp"
#endif

#include <functional>

namespace Weed {
/**
 * A Linear layer with its weight matrix compressed to 4 or 8 bits per element,
 * for inference
 *
 * The weights into each output feature are a vector, which is cut into blocks.
 * Every block is randomly rotated, as given by one seed for the whole matrix,
 * and rounded to a uniform grid with a scale of its own. Since rotation
 * preserves inner products, the weights are never rotated back: forward()
 * applies the same rotation to its input, instead.
 */
struct QuantizedLinear : public Linear {
  enum : tcapint { BLOCK = 64U };

  int bits;
  RotationType rotation_type;
  uint64_t seed;
  SeededRotation rotation;
  tcapint blocks; // in each column
  // Column-major: [blocks, out_features]
  std::vector<real1> scales;
  // [BLOCK * blocks, out_features], in two's complement. For 4 bits, the even
  // elements are in the low half of each byte.
  std::vector<int8_t> codes;

  QuantizedLinear() { mtype = QUANTIZED_LINEAR_T; }
  /**
   * Compress an existing layer
   */
  QuantizedLinear(const Linear &l, const int &bits_, const uint64_t &seed_ = 0U,
                  const RotationType &t = UNITARY_ROTATION);

  /**
   * Bytes for each column of "codes"
   */
  size_t column_bytes() const { return (size_t)(blocks * BLOCK * bits) >> 3U; }

  std::vector<ParameterPtr> parameters() override {
    return bias ? std::vector<ParameterPtr>{bias} : std::vector<ParameterPtr>();
  }

  /**
   * Restore a layer with full-precision weights, for training
   *
   * It has the same outputs as this one, up to float rounding: whatever was
   * rounded away in quantization stays lost.
   */
  LinearPtr dequantize() const;

  /**
   * Never use a GPU for this layer
   */
  void keep_on_cpu() {
#if ENABLE_GPU
    is_gpu_allowed = false;
#endif
    migrate_cpu();
  }

  void migrate_cpu() override;
  void migrate_gpu() override;

  TensorPtr forward(const TensorPtr x) override;
  /**
   * See Linear::forward_many().
   */
  static std::vector<TensorPtr>
  forward_quantized(const TensorPtr x, const std::vector<QuantizedLinear *> &l);
  /**
   * The product with the matrix (without the bias), on the CPU and in this
   * thread alone, so that several threads can each work on a different layer
   *
   * x is column-major, [rows, in_features], and so is the result.
   */
  std::vector<real1> forward_on_thread(const std::vector<real1> &x,
                                       const tcapint &rows) const;
  /**
   * The same, with several threads (if the matrix is large enough for that)
   */
  std::vector<real1> forward_on_cpu(const std::vector<real1> &x,
                                    const tcapint &rows) const;

  void save(std::ostream &) const override;
  /**
   * Load all that follows the module type
   */
  static LinearPtr load_quantized(std::istream &);

private:
  void init();
  void for_columns(
      const size_t &work,
      const std::function<void(const tcapint, const tcapint)> &run) const;
  // Pad column-major input to whole blocks, make it row-major, and rotate it
  std::vector<real1> rotate_input(const real1 *x, const tcapint &rows) const;
  void cpu_matmul(const std::vector<real1> &x, const tcapint &rows,
                  std::vector<real1> &y, const bool &is_parallel = true) const;
#if ENABLE_GPU
  // Set once the matrix is on the GPU
  GpuDevicePtr dev;
  BufferPtr code_buffer;
  BufferPtr scale_buffer;
  BufferPtr arg_buffer;
  // Gives its share of GPU memory back when it is released
  std::shared_ptr<GpuDevice> reservation;
  bool is_gpu_allowed = true;

  bool load_gpu();
#endif
};
typedef std::shared_ptr<QuantizedLinear> QuantizedLinearPtr;
} // namespace Weed
