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

#include "common/seeded_rotation.hpp"
#include "enums/module_type.hpp"
#include "tensors/parameter.hpp"
#include "tensors/symbol_tensor.hpp"

#include <string>

#if QRACK_AVAILABLE
#include "qrack/qfactory.hpp"
#endif

namespace Weed {
struct Module;
typedef std::shared_ptr<Module> ModulePtr;
/**
 * How to store the weights of Linear layers, for Module::convert_weights()
 */
struct WeightFormat {
  /**
   * 4 or 8 to quantize weights, or 0 for full precision
   */
  int bits;
  RotationType rotation_type;
  /**
   * Seed for the next matrix. (Every matrix that is quantized adds 1.)
   *
   * Don't reuse the seed that a model had before it was fine-tuned. The same
   * seed gives the same grid, which rounds small changes back to exactly where
   * they started. With any other seed, they survive.
   */
  uint64_t seed;
  /**
   * Count of the matrices that have been changed
   */
  tcapint converted;

  WeightFormat(const int &b, const RotationType &t = UNITARY_ROTATION,
               const uint64_t &s = 0U)
      : bits(b), rotation_type(t), seed(s), converted(0U) {
    if (b && (b != 4) && (b != 8)) {
      throw std::invalid_argument("Weights can only have 4 or 8 bits, or 0 for "
                                  "full precision!");
    }
    if ((t < NO_ROTATION) || (t > HAAR_ROTATION)) {
      throw std::invalid_argument("Unknown RotationType!");
    }
  }
};
/**
 * Composable module with forward function and parameters for autograd
 * optimization
 */
struct Module {
  ModuleType mtype;
  Module(ModuleType t) : mtype(t) {}
  virtual ~Module() {}
#if QRACK_AVAILABLE
  /**
   * Run inference on a quantum simulator with explicit input and output indices
   * (and setup gradient nodes if in training mode)
   */
  virtual TensorPtr forward(Qrack::QInterfacePtr q,
                            const std::vector<bitLenInt> &c,
                            const bitLenInt &t) {
    throw std::domain_error(
        "Only quantum Module instances apply forward() with QInterface!");
  }
  /**
   * Run inference on a quantum simulator with cached input and output indices
   * (and setup gradient nodes if in training mode)
   */
  virtual TensorPtr forward(Qrack::QInterfacePtr q) {
    throw std::domain_error(
        "Only quantum Module instances apply forward() with QInterface!");
  }
  /**
   * Run inference on a cached quantum simulator with cached input and output
   * indices (and setup gradient nodes if in training mode)
   */
  virtual TensorPtr forward() {
    throw std::domain_error(
        "Only quantum Module instances apply forward() with no parameters!");
  }
#endif
  /**
   * Run inference on a real or complex Tensor (and setup gradient nodes if in
   * training mode)
   */
  virtual TensorPtr forward(const TensorPtr) = 0;
  /**
   * Run inference on a symbolic, real, or complex Tensor (and setup gradient
   * nodes if in training mode)
   */
  virtual TensorPtr forward(const SymbolTensorPtr t) {
    throw std::domain_error(
        "Embedding::forward(x) takes a Tensor, not a SymbolTensor!");
  }
  /**
   * Get the trainable parameters of this module
   */
  virtual std::vector<ParameterPtr> parameters() {
    return std::vector<ParameterPtr>();
  }
  /**
   * Setting in training mode (with gradients)
   */
  virtual void train() {
    std::vector<ParameterPtr> params = parameters();
    for (const auto &p : params) {
      p->train();
    }
  }
  /**
   * Setting in evaluation mode (without gradients)
   */
  virtual void eval() {
    std::vector<ParameterPtr> params = parameters();
    for (const auto &p : params) {
      p->eval();
    }
  }

  /**
   * Migrate all parameters to CPU
   */
  virtual void migrate_cpu() {};

  /**
   * Migrate all parameters to GPU
   */
  virtual void migrate_gpu() {};

  /**
   * Set max KV sequence length
   */
  virtual void set_max_kv_seq_len(tcapint m) {}
  /**
   * Set how a quantized KV cache randomizes keys and values (from the next
   * reset_cache(), if the cache is already in use)
   */
  virtual void set_kv_rotation(RotationType t, uint64_t seed) {}

  /**
   * Convert the weights of every Linear layer that this module contains, in the
   * order in which they are saved. (Optimizers have to register the parameters
   * again, afterward.)
   */
  virtual void convert_weights(WeightFormat &f) {}
  /**
   * Convert "m", whether it contains Linear layers or is one, and return the
   * result (which is "m" itself, except for a Linear layer that changes)
   */
  static ModulePtr convert_weights(const ModulePtr &m, WeightFormat &f);

  /**
   * Reset KV cache
   */
  virtual void reset_cache() {}

  /**
   * How many sequence positions are already held in the KV cache? (This is 0
   * if the module has no KV cache, or if the cache is bypassed, as it is in
   * training mode.)
   */
  virtual tcapint get_kv_cache_len() const { return 0U; }

  /**
   * Set the absolute sequence position of the first token of the next input.
   * (When a KV cache is in use, forward() only receives the new tokens, so
   * positional encodings need to know how many tokens came before.)
   */
  virtual void set_seq_offset(tcapint o) {}

  /**
   * Set the token ids of the next input, for modules inside of a model that use
   * them again, after the embedding.
   */
  virtual void set_token_ids(const SymbolTensorPtr &ids) {}

  /**
   * Serialize storage to ostream
   */
  virtual void save(std::ostream &) const;
  /**
   * Load serialized storage from istream
   */
  static ModulePtr load(std::istream &);
  /**
   * Load from a file. Very large lookup tables stay in the file, and are read
   * from there when they are used, so don't change or delete it while the model
   * is in use. (From an istream, everything is read into memory.)
   */
  static ModulePtr load_file(const std::string &path);
  /**
   * Save to a file. (This can safely replace the file that the model was loaded
   * from: it is only replaced once the new one is complete.)
   */
  void save_file(const std::string &path) const;
  /**
   * Static helper function for module serialization to ostream
   */
  static void write_module_type(std::ostream &out, const ModuleType &x) {
    out.write(reinterpret_cast<const char *>(&x), sizeof(ModuleType));
  }
  /**
   * Static helper function for module de-serialization from istream
   */
  static void read_module_type(std::istream &in, ModuleType &x) {
    in.read(reinterpret_cast<char *>(&x), sizeof(ModuleType));
  }
};
} // namespace Weed
