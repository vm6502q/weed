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

#include "modules/ngram_layer.hpp"
#include "common/serializer.hpp"
#include "ops/dense.hpp"
#include "ops/dense_grad.hpp"
#include "storage/all_storage.hpp"

#include <algorithm>
#include <cmath>
#include <cstring>
#include <numeric>

namespace Weed {
// ---------------------------------------------------------------------------
// RowTable
// ---------------------------------------------------------------------------
static thread_local std::string table_path;

RowTable::FileScope::FileScope(const std::string &path) : previous(table_path) {
  table_path = path;
}
RowTable::FileScope::~FileScope() { table_path = previous; }

RowTable::RowTable(const tcapint &dim_, const std::vector<real1> &values)
    : rows(values.size() / dim_), dim(dim_), bits(32) {
  std::vector<float> v(values.begin(), values.end());
  data.resize(rows * row_bytes());
  std::memcpy(data.data(), v.data(), data.size());
}

std::vector<real1> RowTable::read(const std::vector<tcapint> &ids) {
  const size_t bytes = row_bytes();
  std::vector<real1> out(ids.size() * dim);
  // (In order of place in the file, each row only once)
  std::vector<size_t> order(ids.size());
  std::iota(order.begin(), order.end(), 0U);
  std::sort(
      order.begin(), order.end(),
      [&ids](const size_t &a, const size_t &b) { return ids[a] < ids[b]; });
  std::vector<char> buffer(bytes);
  for (size_t k = 0U; k < order.size(); ++k) {
    const tcapint id = ids[order[k]];
    real1 *y = out.data() + order[k] * dim;
    if (id >= rows) {
      throw std::invalid_argument("RowTable index is out of range!");
    }
    if (k && (id == ids[order[k - 1U]])) {
      const real1 *same = out.data() + order[k - 1U] * dim;
      std::copy(same, same + dim, y);
      continue;
    }
    const char *row = buffer.data();
    if (path.empty()) {
      row = data.data() + id * bytes;
    } else {
      file.clear();
      file.seekg((std::streamoff)(offset + id * bytes));
      file.read(buffer.data(), (std::streamsize)bytes);
      if (!file) {
        throw std::runtime_error("Can't read from the model file: " + path);
      }
    }
    if (bits == 8) {
      float scale;
      std::memcpy(&scale, row, sizeof(scale));
      const int8_t *c = reinterpret_cast<const int8_t *>(row + sizeof(scale));
      for (tcapint j = 0U; j < dim; ++j) {
        y[j] = (real1)(scale * (float)c[j]);
      }
    } else {
      for (tcapint j = 0U; j < dim; ++j) {
        uint32_t u;
        if (bits == 16) {
          uint16_t h;
          std::memcpy(&h, row + 2U * j, sizeof(h));
          u = ((uint32_t)h) << 16U;
        } else {
          std::memcpy(&u, row + 4U * j, sizeof(u));
        }
        float v;
        std::memcpy(&v, &u, sizeof(v));
        y[j] = (real1)v;
      }
    }
  }

  return out;
}

void RowTable::save(std::ostream &os) const {
  Serializer::write_tcapint(os, rows);
  Serializer::write_tcapint(os, dim);
  Serializer::write_symint(os, bits);
  const uint64_t bytes = (uint64_t)rows * row_bytes();
  if (path.empty()) {
    os.write(data.data(), (std::streamsize)bytes);
    return;
  }
  std::vector<char> buffer((size_t)std::min(bytes, (uint64_t)1U << 24U));
  file.clear();
  file.seekg((std::streamoff)offset);
  for (uint64_t i = 0U; i < bytes; i += buffer.size()) {
    const std::streamsize n =
        (std::streamsize)std::min((uint64_t)buffer.size(), bytes - i);
    file.read(buffer.data(), n);
    if (!file) {
      throw std::runtime_error("Can't read from the model file: " + path);
    }
    os.write(buffer.data(), n);
  }
}

RowTablePtr RowTable::load(std::istream &is) {
  RowTablePtr t = std::make_shared<RowTable>();
  Serializer::read_tcapint(is, t->rows);
  Serializer::read_tcapint(is, t->dim);
  Serializer::read_symint(is, t->bits);
  if ((t->bits != 8) && (t->bits != 16) && (t->bits != 32)) {
    throw std::invalid_argument("RowTable must use 8, 16, or 32 bits!");
  }
  const uint64_t bytes = (uint64_t)t->rows * t->row_bytes();
  if (table_path.empty()) {
    t->data.resize((size_t)bytes);
    is.read(t->data.data(), (std::streamsize)bytes);
  } else {
    t->path = table_path;
    t->offset = (uint64_t)is.tellg();
    // (Rows are read one by one, so a buffer would only read too much.)
    t->file.rdbuf()->pubsetbuf(nullptr, 0);
    t->file.open(t->path, std::ios::in | std::ios::binary);
    // Is all of it there?
    t->file.seekg(0, std::ios::end);
    if (!t->file || ((uint64_t)t->file.tellg() < (t->offset + bytes))) {
      throw std::runtime_error("The model file is incomplete: " + t->path);
    }
    is.seekg((std::streamoff)bytes, std::ios::cur);
  }
  if (!is) {
    throw std::runtime_error("The model file is incomplete!");
  }

  return t;
}

// ---------------------------------------------------------------------------
// NgramLayer
// ---------------------------------------------------------------------------
void NgramLayer::check() const {
  const tcapint width = streams * d_model;
  if (!d_model || !streams || (ngram_size < 2U) || !heads_per_ngram ||
      !conv_size || (multipliers.size() != ngram_size) ||
      (sizes.size() != heads()) || (offsets.size() != heads())) {
    throw std::invalid_argument("NgramLayer needs nonzero sizes, a multiplier "
                                "for each token of an n-gram, and a size and "
                                "an offset for each head!");
  }
  for (tcapint i = 0U; i < heads(); ++i) {
    if ((sizes[i] < 1) || (offsets[i] < 0) ||
        ((tcapint)(offsets[i] + sizes[i]) > table->rows)) {
      throw std::invalid_argument("NgramLayer heads don't fit in the table!");
    }
  }
  if ((W_key->in_features != (heads() * table->dim)) ||
      (W_value->in_features != W_key->in_features) ||
      (W_key->out_features != width) || (W_value->out_features != d_model)) {
    throw std::invalid_argument("NgramLayer size mismatch!");
  }
}

std::vector<ParameterPtr> NgramLayer::parameters() {
  std::vector<ParameterPtr> out{norm_key, norm_query, norm_conv, conv};
  for (const LinearPtr &l : {W_key, W_value}) {
    const std::vector<ParameterPtr> p = l->parameters();
    out.insert(out.end(), p.begin(), p.end());
  }

  return out;
}

std::vector<tcapint> NgramLayer::hash(const std::vector<symint> &ids,
                                      const tcapint &B, const tcapint &T) {
  const tcapint context = ngram_size - 1U;
  if (!cache_batch) {
    cache_batch = B;
    last_ids.assign(B * context, separator);
    conv_state.assign(B * history() * streams * d_model, ZERO_R1);
  } else if (cache_batch != B) {
    throw std::invalid_argument("NgramLayer batch size changed while its state "
                                "is in use! (Call reset_cache() first.)");
  }

  std::vector<tcapint> out;
  out.reserve(B * T * heads());
  for (tcapint b = 0U; b < B; ++b) {
    symint *last = last_ids.data() + b * context;
    std::vector<symint> all(last, last + context);
    for (tcapint t = 0U; t < T; ++t) {
      all.push_back(ids[b + B * t]);
    }
    for (tcapint t = 0U; t < T; ++t) {
      // (These products are meant to overflow, which takes unsigned integers.)
      uint64_t mixed = (uint64_t)all[t + context] * (uint64_t)multipliers[0U];
      bool is_ended = false;
      for (tcapint i = 1U; i < ngram_size; ++i) {
        const symint id = all[t + context - i];
        is_ended = is_ended || (id == separator);
        mixed ^=
            (uint64_t)(is_ended ? separator : id) * (uint64_t)multipliers[i];
        for (tcapint k = 0U; k < heads_per_ngram; ++k) {
          const tcapint h = (i - 1U) * heads_per_ngram + k;
          int64_t signed_mixed;
          std::memcpy(&signed_mixed, &mixed, sizeof(mixed));
          int64_t r = signed_mixed % (int64_t)sizes[h];
          if (r < 0) {
            r += (int64_t)sizes[h];
          }
          out.push_back((tcapint)(r + (int64_t)offsets[h]));
        }
      }
    }
    std::copy(all.end() - context, all.end(), last);
  }

  return out;
}

// The signed square root of an inner product of d_model features (scaled as for
// attention)
static real1 signed_root(const real1 &dot, const tcapint &d_model) {
  const real1_f v = (real1_f)dot / std::sqrt((real1_f)d_model);
  const real1_f root = std::sqrt(std::max(std::abs(v), (real1_f)1e-6f));
  return (real1)((v > ZERO_R1_F) ? root : ((v < ZERO_R1_F) ? -root : v));
}

std::vector<real1> NgramLayer::look_up(const tcapint &B, const tcapint &T) {
  const tcapint rows = B * T;
  if (!token_ids || (token_ids->get_broadcast_size() != rows)) {
    throw std::invalid_argument(
        "NgramLayer needs the ids of its tokens, from set_token_ids()!");
  }
  std::vector<symint> ids(rows);
  const SymbolTensorPtr tc = token_ids->cast(DeviceTag::CPU);
  const IntStorage &is = *static_cast<IntStorage *>(tc->storage.get());
  for (tcapint i = 0U; i < rows; ++i) {
    ids[i] = is[tc->get_storage_index(i)];
  }
  token_ids = nullptr;

  // The rows of the table for one token, one after the other, are its features.
  const tcapint features = heads() * table->dim;
  const std::vector<real1> found = table->read(hash(ids, B, T));
  std::vector<real1> e(rows * features);
  for (tcapint b = 0U; b < B; ++b) {
    for (tcapint t = 0U; t < T; ++t) {
      const real1 *f = found.data() + (t + T * b) * features;
      for (tcapint j = 0U; j < features; ++j) {
        e[b + B * (t + T * j)] = f[j];
      }
    }
  }

  return e;
}

void NgramLayer::add_to(std::vector<real1> &x, const tcapint &B,
                        const tcapint &T) {
  const tcapint rows = B * T;
  const tcapint width = streams * d_model;
  const std::vector<real1> e = look_up(B, T);
  const tcapint features = heads() * table->dim;
  const std::vector<TensorPtr> h = Linear::forward_many(
      std::make_shared<Tensor>(e, std::vector<tcapint>{B, T, features}, false,
                               DeviceTag::CPU),
      {W_key, W_value});
  std::vector<real1> key = to_heap(h[0U]);
  const std::vector<real1> value = to_heap(h[1U]);
  const std::vector<real1> kw = to_heap(norm_key);
  const std::vector<real1> qw = to_heap(norm_query);
  const std::vector<real1> cw = to_heap(norm_conv);
  const std::vector<real1> w = to_heap(conv);

  std::vector<real1> gated(rows * width), normed(rows * width);
  std::vector<real1> query(rows * d_model);
  for (tcapint s = 0U; s < streams; ++s) {
    const tcapint o = s * d_model;
    real1 *k = key.data() + o * rows;
    dense_rms_norm(k, kw.data() + o, rows, d_model, eps, k);
    dense_rms_norm(x.data() + o * rows, qw.data() + o, rows, d_model, eps,
                   query.data());
    std::vector<real1> gate(rows, ZERO_R1);
    for (tcapint j = 0U; j < d_model; ++j) {
      for (tcapint r = 0U; r < rows; ++r) {
        gate[r] += k[r + j * rows] * query[r + j * rows];
      }
    }
    for (real1 &g : gate) {
      g = signed_root(g, d_model);
    }
    dense_sigmoid(gate.data(), rows);
    real1 *y = gated.data() + o * rows;
    for (tcapint j = 0U; j < d_model; ++j) {
      for (tcapint r = 0U; r < rows; ++r) {
        y[r + j * rows] = gate[r] * value[r + j * rows];
      }
    }
    dense_rms_norm(y, cw.data() + o, rows, d_model, eps,
                   normed.data() + o * rows);
  }

  // A causal convolution of each feature, with gaps of ngram_size tokens
  const tcapint past = history();
  for (tcapint b = 0U; b < B; ++b) {
    real1 *state = conv_state.data() + b * past * width;
    std::vector<real1> in((past + T) * width);
    std::copy(state, state + past * width, in.begin());
    for (tcapint j = 0U; j < width; ++j) {
      for (tcapint t = 0U; t < T; ++t) {
        in[j + (past + t) * width] = normed[b + B * (t + T * j)];
      }
    }
    std::vector<real1> sum(width);
    for (tcapint t = 0U; t < T; ++t) {
      std::fill(sum.begin(), sum.end(), ZERO_R1);
      for (tcapint i = 0U; i < conv_size; ++i) {
        const real1 *v = in.data() + (t + i * ngram_size) * width;
        for (tcapint j = 0U; j < width; ++j) {
          sum[j] += w[i + j * conv_size] * v[j];
        }
      }
      for (tcapint j = 0U; j < width; ++j) {
        const tcapint r = b + B * (t + T * j);
        x[r] += gated[r] + sum[j] / (ONE_R1 + (real1)std::exp(-sum[j]));
      }
    }
    std::copy(in.end() - past * width, in.end(), state);
  }
}

TensorPtr NgramLayer::forward(const TensorPtr x) {
  if ((x->shape.size() != 3U) || (x->shape[2U] != (streams * d_model))) {
    throw std::invalid_argument("NgramLayer input must have shape [batch, "
                                "tokens, streams * d_model]!");
  }
  if (x->requires_grad || norm_key->requires_grad) {
    return forward_train(x);
  }
  std::vector<real1> v = to_heap(x);
  add_to(v, x->shape[0U], x->shape[1U]);

  return std::make_shared<Tensor>(v, x->shape, false, DeviceTag::CPU);
}

TensorPtr NgramLayer::forward_train(const TensorPtr &x) {
  const tcapint B = x->shape[0U];
  const tcapint T = x->shape[1U];
  const tcapint d = d_model;
  const size_t size = B * T * d; // of one stream
  const size_t rows = B * T;
  reset_cache();
  const TensorPtr e = std::make_shared<Tensor>(
      look_up(B, T), std::vector<tcapint>{B, T, heads() * table->dim});
  reset_cache();

  const TensorPtr key =
      dense_rms_norm_result(W_key->forward(e), norm_key, streams, eps);
  const TensorPtr query = dense_rms_norm_result(x, norm_query, streams, eps);
  const TensorPtr value = W_value->forward(e);

  // A gate for each row and stream, times the value
  const std::vector<real1> kv = to_heap(key);
  const std::vector<real1> qv = to_heap(query);
  const std::vector<real1> vv = to_heap(value);
  std::vector<real1> root(rows * streams, ZERO_R1);
  for (size_t i = 0U; i < kv.size(); ++i) {
    root[i % rows + (i / size) * rows] += kv[i] * qv[i];
  }
  std::vector<real1> gate(root.size());
  for (size_t i = 0U; i < root.size(); ++i) {
    root[i] = signed_root(root[i], d);
    gate[i] = dense_sigmoid(root[i]);
  }
  std::vector<real1> gv(kv.size());
  for (size_t i = 0U; i < gv.size(); ++i) {
    gv[i] = gate[i % rows + (i / size) * rows] * vv[i % size];
  }
  const TensorPtr gated = dense_result(
      gv, x->shape, {key, query, value},
      [=](const std::vector<real1> &dy, const std::vector<real1 *> &dx) {
        std::vector<real1> dg(gate.size(), ZERO_R1);
        for (size_t i = 0U; i < dy.size(); ++i) {
          const size_t r = i % rows + (i / size) * rows;
          dg[r] += dy[i] * vv[i % size];
          if (dx[2U]) {
            dx[2U][i % size] += dy[i] * gate[r];
          }
        }
        for (size_t r = 0U; r < dg.size(); ++r) {
          // (Below this, the root is that of a constant.)
          const bool is_flat = !(std::abs(root[r]) > (real1)1e-3f);
          dg[r] *= is_flat ? ZERO_R1
                           : (gate[r] * (ONE_R1 - gate[r]) /
                              ((real1)2 * std::abs(root[r]) *
                               (real1)std::sqrt((real1_f)d)));
        }
        for (size_t i = 0U; i < dy.size(); ++i) {
          const real1 g = dg[i % rows + (i / size) * rows];
          if (dx[0U]) {
            dx[0U][i] += g * qv[i];
          }
          if (dx[1U]) {
            dx[1U][i] += g * kv[i];
          }
        }
      });

  // The convolution, and the sum of everything
  const TensorPtr normed =
      dense_rms_norm_result(gated, norm_conv, streams, eps);
  const std::vector<real1> nv = to_heap(normed);
  const std::vector<real1> w = to_heap(conv);
  const tcapint width = streams * d_model;
  const tcapint n = conv_size;
  const size_t gap = ngram_size * B;
  std::vector<real1> sum(nv.size(), ZERO_R1);
  // For each feature j and weight i, the first row with an input is "first".
  const auto for_each =
      [=](const std::function<void(size_t, size_t, size_t, size_t)> &fn) {
        for (tcapint j = 0U; j < width; ++j) {
          for (tcapint i = 0U; i < n; ++i) {
            const size_t back = (n - 1U - i) * gap;
            if (back < rows) {
              fn(i + j * n, j * rows, back, rows - back);
            }
          }
        }
      };
  for_each([&](size_t c, size_t o, size_t back, size_t count) {
    dense_axpy(w[c], nv.data() + o, sum.data() + o + back, count);
  });
  std::vector<real1> out = to_heap(x);
  for (size_t i = 0U; i < out.size(); ++i) {
    out[i] += gv[i] + sum[i] * dense_sigmoid(sum[i]);
  }

  return dense_result(
      out, x->shape, {x, gated, normed, conv},
      [=](const std::vector<real1> &dy, const std::vector<real1 *> &dx) {
        std::vector<real1> ds(dy.size());
        for (size_t i = 0U; i < dy.size(); ++i) {
          ds[i] = dy[i] * dense_silu_slope(sum[i]);
          for (const size_t k : {0U, 1U}) {
            if (dx[k]) {
              dx[k][i] += dy[i];
            }
          }
        }
        for_each([&](size_t c, size_t o, size_t back, size_t count) {
          if (dx[2U]) {
            dense_axpy(w[c], ds.data() + o + back, dx[2U] + o, count);
          }
          if (dx[3U]) {
            dx[3U][c] += dense_dot(ds.data() + o + back, nv.data() + o, count);
          }
        });
      });
}

void NgramLayer::save(std::ostream &os) const {
  Module::save(os);
  Serializer::write_tcapint(os, d_model);
  Serializer::write_tcapint(os, streams);
  Serializer::write_tcapint(os, ngram_size);
  Serializer::write_tcapint(os, heads_per_ngram);
  Serializer::write_symint(os, separator);
  Serializer::write_tcapint(os, conv_size);
  Serializer::write_real1_f(os, eps);
  for (const std::vector<symint> *v : {&multipliers, &sizes, &offsets}) {
    for (const symint &i : *v) {
      Serializer::write_symint(os, i);
    }
  }
  W_key->save(os);
  W_value->save(os);
  norm_key->save(os);
  norm_query->save(os);
  norm_conv->save(os);
  conv->save(os);
  table->save(os);
}

ModulePtr NgramLayer::load_ngram(std::istream &is) {
  NgramLayerPtr m = std::make_shared<NgramLayer>();
  Serializer::read_tcapint(is, m->d_model);
  Serializer::read_tcapint(is, m->streams);
  Serializer::read_tcapint(is, m->ngram_size);
  Serializer::read_tcapint(is, m->heads_per_ngram);
  Serializer::read_symint(is, m->separator);
  Serializer::read_tcapint(is, m->conv_size);
  Serializer::read_real1_f(is, m->eps);
  if (!is || (m->ngram_size > 64U) || (m->heads_per_ngram > 4096U)) {
    throw std::invalid_argument("NgramLayer has unlikely sizes!");
  }
  m->multipliers.resize(m->ngram_size);
  m->sizes.resize(m->heads());
  m->offsets.resize(m->heads());
  for (std::vector<symint> *v :
       {&(m->multipliers), &(m->sizes), &(m->offsets)}) {
    for (symint &i : *v) {
      Serializer::read_symint(is, i);
    }
  }
  m->W_key = std::dynamic_pointer_cast<Linear>(Module::load(is));
  m->W_value = std::dynamic_pointer_cast<Linear>(Module::load(is));
  m->norm_key = Parameter::load(is);
  m->norm_query = Parameter::load(is);
  m->norm_conv = Parameter::load(is);
  m->conv = Parameter::load(is);
  m->table = RowTable::load(is);
  m->check();

  return m;
}
} // namespace Weed
