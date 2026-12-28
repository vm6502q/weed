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

#include "modules/hyper_connection.hpp"
#include "modules/ngram_layer.hpp"

namespace Weed {
/**
 * Decoder layer with hyper-connections (like for Qwen4)
 *
 * This is QwenDecoderLayer with several residual streams. The first layer
 * starts them all with the same input: it takes [batch, tokens, d_model], as
 * well as [batch, tokens, streams * d_model]. The output has all streams, for a
 * HyperConnection at the end of the model.
 */
struct HyperDecoderLayer : public Module {
  NgramLayerPtr ngram; // optional
  HyperConnectionPtr mixer_connection;
  ModulePtr mixer; // MultiHeadAttention, or GatedDeltaNet
  HyperConnectionPtr mlp_connection;
  ModulePtr mlp; // SwiGLU, or MixtureOfExperts

  HyperDecoderLayer() : Module(HYPER_DECODER_LAYER_T) {}
  HyperDecoderLayer(HyperConnectionPtr c1, ModulePtr mixer_,
                    HyperConnectionPtr c2, ModulePtr mlp_,
                    NgramLayerPtr ngram_ = nullptr)
      : Module(HYPER_DECODER_LAYER_T), ngram(ngram_), mixer_connection(c1),
        mixer(mixer_), mlp_connection(c2), mlp(mlp_) {}

  /**
   * All parts that are in use, in the order in which they are saved
   */
  std::vector<ModulePtr> parts() const {
    std::vector<ModulePtr> p;
    if (ngram) {
      p.push_back(ngram);
    }
    p.insert(p.end(), {mixer_connection, mixer, mlp_connection, mlp});

    return p;
  }

  std::vector<ParameterPtr> parameters() override {
    std::vector<ParameterPtr> out;
    for (const ModulePtr &m : parts()) {
      const std::vector<ParameterPtr> p = m->parameters();
      out.insert(out.end(), p.begin(), p.end());
    }

    return out;
  }
  void train() override {
    for (const ModulePtr &m : parts()) {
      m->train();
    }
  }
  void eval() override {
    for (const ModulePtr &m : parts()) {
      m->eval();
    }
  }
  void migrate_cpu() override {
    for (const ModulePtr &m : parts()) {
      m->migrate_cpu();
    }
  }
  void migrate_gpu() override {
    for (const ModulePtr &m : parts()) {
      m->migrate_gpu();
    }
  }
  void convert_weights(WeightFormat &f) override {
    for (const ModulePtr &m : parts()) {
      m->convert_weights(f);
    }
  }
  void set_max_kv_seq_len(tcapint n) override { mixer->set_max_kv_seq_len(n); }
  void set_kv_rotation(RotationType t, uint64_t seed) override {
    mixer->set_kv_rotation(t, seed);
  }
  void reset_cache() override {
    for (const ModulePtr &m : parts()) {
      m->reset_cache();
    }
  }
  tcapint get_kv_cache_len() const override {
    return mixer->get_kv_cache_len();
  }
  void set_token_ids(const SymbolTensorPtr &ids) override {
    if (ngram) {
      ngram->set_token_ids(ids);
    }
  }

  TensorPtr forward(const TensorPtr x) override;

  void save(std::ostream &os) const override;
  /**
   * Load all that follows the module type
   */
  static ModulePtr load_layer(std::istream &is);

private:
  TensorPtr forward_train(const TensorPtr &x);
};
typedef std::shared_ptr<HyperDecoderLayer> HyperDecoderLayerPtr;
} // namespace Weed
