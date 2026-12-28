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

#include "modules/hyper_decoder_layer.hpp"
#include "common/serializer.hpp"
#include "ops/dense.hpp"

namespace Weed {
TensorPtr HyperDecoderLayer::forward(const TensorPtr x) {
  if (x->requires_grad || mixer_connection->norm->requires_grad) {
    throw std::domain_error("HyperDecoderLayer is only for inference!");
  }
  const tcapint d = mixer_connection->d_model;
  const tcapint streams = mixer_connection->streams;
  if ((x->shape.size() != 3U) ||
      ((x->shape[2U] != d) && (x->shape[2U] != (streams * d)))) {
    throw std::invalid_argument("HyperDecoderLayer input must have shape "
                                "[batch, tokens, d_model], or d_model for each "
                                "stream!");
  }
  const tcapint B = x->shape[0U];
  const tcapint T = x->shape[1U];
  const tcapint rows = B * T;

  std::vector<real1> h = to_heap(x);
  if ((x->shape[2U] == d) && (streams > 1U)) {
    h.resize(rows * streams * d);
    for (tcapint s = 1U; s < streams; ++s) {
      std::copy(h.begin(), h.begin() + rows * d, h.begin() + s * rows * d);
    }
  }

  if (ngram) {
    ngram->add_to(h, B, T);
  }
  std::vector<real1> inject;
  const auto run = [&](const HyperConnection &c, const ModulePtr &m) {
    const TensorPtr in = std::make_shared<Tensor>(c.mix(h, rows, &inject),
                                                  std::vector<tcapint>{B, T, d},
                                                  false, DeviceTag::CPU);
    c.add_to(h, to_heap(m->forward(in)), inject, rows);
  };
  run(*mixer_connection, mixer);
  run(*mlp_connection, mlp);

  return std::make_shared<Tensor>(h, std::vector<tcapint>{B, T, streams * d},
                                  false, DeviceTag::CPU);
}

void HyperDecoderLayer::save(std::ostream &os) const {
  Module::save(os);
  Serializer::write_bool(os, !!ngram);
  for (const ModulePtr &m : parts()) {
    m->save(os);
  }
}

ModulePtr HyperDecoderLayer::load_layer(std::istream &is) {
  HyperDecoderLayerPtr l = std::make_shared<HyperDecoderLayer>();
  bool has_ngram;
  Serializer::read_bool(is, has_ngram);
  if (has_ngram) {
    l->ngram = std::dynamic_pointer_cast<NgramLayer>(Module::load(is));
  }
  l->mixer_connection =
      std::dynamic_pointer_cast<HyperConnection>(Module::load(is));
  l->mixer = Module::load(is);
  l->mlp_connection =
      std::dynamic_pointer_cast<HyperConnection>(Module::load(is));
  l->mlp = Module::load(is);

  return l;
}
} // namespace Weed
