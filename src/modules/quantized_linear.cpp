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

#include "modules/quantized_linear.hpp"
#include "common/parallel_for.hpp"
#include "common/serializer.hpp"
#include "common/simd_clones.hpp"
#include "ops/dense.hpp"
#include "storage/all_storage.hpp"

#include <algorithm>
#include <cstring>
#include <iostream>
#include <memory>
#if WEED_ENABLE_PTHREAD
#include <future>
#endif

namespace Weed {
// Step size of the uniform quantizer with the least mean squared error, for a
// standard normal distribution
static real1_f quantizer_step(const int &bits) {
  return (bits == 4) ? 0.3352f : 0.0308f;
}

// Product of every (rotated) input row with one column of the matrix
WEED_SIMD_CLONES
static void dot_column(const int8_t *codes, const real1 *scales, const real1 *x,
                       const size_t rows, const size_t blocks, real1 *out) {
  constexpr size_t BLOCK = QuantizedLinear::BLOCK;
  constexpr size_t LANES = 16U;
  const size_t width = blocks * BLOCK;
  for (size_t m = 0U; m < rows; ++m) {
    out[m] = ZERO_R1;
  }
  for (size_t b = 0U; b < blocks; ++b) {
    const int8_t *c = codes + b * BLOCK;
    real1 w[BLOCK];
    for (size_t j = 0U; j < BLOCK; ++j) {
      w[j] = ((real1)c[j] + (real1)0.5f) * scales[b];
    }
    for (size_t m = 0U; m < rows; ++m) {
      const real1 *v = x + b * BLOCK + m * width;
      // (Separate sums let the compiler vectorize this, in strict arithmetic.)
      real1 acc[LANES] = {};
      for (size_t j = 0U; j < BLOCK; j += LANES) {
        for (size_t k = 0U; k < LANES; ++k) {
          acc[k] += w[j + k] * v[j + k];
        }
      }
      real1 sum = ZERO_R1;
      for (size_t k = 0U; k < LANES; ++k) {
        sum += acc[k];
      }
      out[m] += sum;
    }
  }
}

static void unpack_nibbles(const int8_t *in, const size_t &bytes, int8_t *out) {
  for (size_t i = 0U; i < bytes; ++i) {
    const int b = in[i];
    out[i << 1U] = (int8_t)(((b & 15) ^ 8) - 8);
    out[(i << 1U) | 1U] = (int8_t)(b >> 4);
  }
}

void QuantizedLinear::init() {
  if ((bits != 4) && (bits != 8)) {
    throw std::invalid_argument("QuantizedLinear must use 4 or 8 bits!");
  }
  blocks = (in_features + BLOCK - 1U) / BLOCK;
  rotation = SeededRotation(rotation_type, seed, BLOCK);
#if ENABLE_GPU && WEED_ENABLE_ENV_VARS
  const char *d = getenv("WEED_QUANTIZED_DEVICE");
  is_gpu_allowed = !d || (std::string(d) != "cpu");
#endif
}

// Split the columns of the matrix between threads, if "work" (in elements) is
// enough for it. (ParallelFor splits work by the count of items, and columns
// are large items.)
void QuantizedLinear::for_columns(
    const size_t &work,
    const std::function<void(const tcapint, const tcapint)> &run) const {
#if WEED_ENABLE_PTHREAD
  const tcapint MIN_WORK = 1U << 19U;
  const tcapint threads =
      std::min((tcapint)pfControl.GetNumCores(), (tcapint)work / MIN_WORK);
  if (threads > 1U) {
    const tcapint stride = (out_features + threads - 1U) / threads;
    std::vector<std::future<void>> futures;
    for (tcapint n = stride; n < out_features; n += stride) {
      futures.push_back(std::async(std::launch::async, run, n,
                                   std::min(n + stride, out_features)));
    }
    run(0U, stride);
    for (std::future<void> &f : futures) {
      f.get();
    }

    return;
  }
#endif
  run(0U, out_features);
}

QuantizedLinear::QuantizedLinear(const Linear &l, const int &bits_,
                                 const uint64_t &seed_, const RotationType &t) {
  mtype = QUANTIZED_LINEAR_T;
  in_features = l.in_features;
  out_features = l.out_features;
  bias = l.bias;
  bits = bits_;
  seed = seed_;
  rotation_type = t;
  init();

  if (l.weight->storage->dtype != DType::REAL) {
    throw std::invalid_argument("QuantizedLinear is only for real weights!");
  }
  const TensorPtr w = l.weight->cast(DeviceTag::CPU);
  const RealStorage &ws = *static_cast<RealStorage *>(w->storage.get());
  const real1_f grid = quantizer_step(bits);
  const int half = 1 << (bits - 1);
  scales.assign(blocks * out_features, ZERO_R1);
  codes.assign(column_bytes() * out_features, 0);
  const auto run = [&](const tcapint begin, const tcapint end) {
    std::vector<real1> v(blocks * BLOCK);
    for (tcapint n = begin; n < end; ++n) {
      std::fill(v.begin(), v.end(), ZERO_R1);
      for (tcapint k = 0U; k < in_features; ++k) {
        v[k] = ws[w->offset + k * w->stride[0U] + n * w->stride[1U]];
      }
      rotation.apply(v.data(), v.size());
      for (tcapint b = 0U; b < blocks; ++b) {
        const real1 *vb = v.data() + b * BLOCK;
        real1_f sqr = ZERO_R1_F;
        for (tcapint j = 0U; j < BLOCK; ++j) {
          sqr += (real1_f)vb[j] * (real1_f)vb[j];
        }
        const real1_f step = grid * std::sqrt(sqr / BLOCK);
        if (!(step > ZERO_R1_F)) {
          continue;
        }
        real1_f dot = ZERO_R1_F;
        real1_f norm = ZERO_R1_F;
        for (tcapint j = 0U; j < BLOCK; ++j) {
          const int q =
              std::max(-half, std::min(half - 1,
                                       (int)std::floor((real1_f)vb[j] / step)));
          dot += (q + 0.5f) * (real1_f)vb[j];
          norm += (q + 0.5f) * (q + 0.5f);
          const size_t e = b * BLOCK + j;
          int8_t *c = codes.data() + n * column_bytes();
          if (bits == 8) {
            c[e] = (int8_t)q;
          } else {
            c[e >> 1U] |= (int8_t)((q & 15) << ((e & 1U) << 2U));
          }
        }
        // The least-squares scale, given the codes
        scales[b + n * blocks] = (real1)(dot / norm);
      }
    }
  };
  for_columns(blocks * BLOCK * out_features, run);
}

LinearPtr QuantizedLinear::dequantize() const {
  const std::vector<tcapint> shape{in_features, out_features};
  const std::vector<tcapint> stride{1U, in_features};
  const size_t bytes = column_bytes();
  const size_t width = blocks * BLOCK;
  CpuRealStoragePtr s =
      std::make_shared<CpuRealStorage>(in_features * out_features);
  real1 *w = s->data.get();
  for_columns(
      width * out_features, [&](const tcapint begin, const tcapint end) {
        std::vector<int8_t> unpacked((bits == 4) ? width : 0U);
        std::vector<real1> v(width);
        for (tcapint n = begin; n < end; ++n) {
          const int8_t *c = codes.data() + n * bytes;
          if (bits == 4) {
            unpack_nibbles(c, bytes, unpacked.data());
            c = unpacked.data();
          }
          for (size_t j = 0U; j < width; ++j) {
            v[j] = ((real1)c[j] + (real1)0.5f) * scales[j / BLOCK + n * blocks];
          }
          rotation.apply_inverse(v.data(), width);
          // (Inputs are padded with zeros, so the padding never has any
          // effect.)
          std::copy(v.begin(), v.begin() + in_features, w + n * in_features);
        }
      });

  LinearPtr l = std::make_shared<Linear>();
  l->in_features = in_features;
  l->out_features = out_features;
  l->weight = std::make_shared<Parameter>(shape, stride, true, DType::REAL,
                                          DeviceTag::CPU);
  l->weight->storage = s;
  l->bias = bias;

  return l;
}

ModulePtr Module::convert_weights(const ModulePtr &m, WeightFormat &f) {
  LinearPtr l;
  if (m->mtype == QUANTIZED_LINEAR_T) {
    const QuantizedLinear &q = *static_cast<QuantizedLinear *>(m.get());
    if ((q.bits == f.bits) && (q.rotation_type == f.rotation_type) &&
        (q.seed == f.seed)) {
      // (This would only add rounding error.)
      ++(f.seed);
      return m;
    }
    l = q.dequantize();
  } else if (m->mtype == LINEAR_T) {
    l = std::static_pointer_cast<Linear>(m);
    if (!f.bits || (l->weight->storage->dtype != DType::REAL)) {
      return m;
    }
  } else {
    m->convert_weights(f);
    return m;
  }

  ++(f.converted);
  if (!f.bits) {
    return l;
  }

  return std::make_shared<QuantizedLinear>(*l, f.bits, (f.seed)++,
                                           f.rotation_type);
}

std::vector<real1> QuantizedLinear::rotate_input(const real1 *x,
                                                 const tcapint &rows) const {
  const size_t width = blocks * BLOCK;
  std::vector<real1> in(rows * width);
  for (tcapint k = 0U; k < in_features; ++k) {
    for (tcapint m = 0U; m < rows; ++m) {
      in[k + m * width] = x[m + k * rows];
    }
  }
  rotation.apply(in.data(), in.size());

  return in;
}

std::vector<real1>
QuantizedLinear::forward_on_thread(const std::vector<real1> &x,
                                   const tcapint &rows) const {
  std::vector<real1> y(rows * out_features);
  cpu_matmul(rotate_input(x.data(), rows), rows, y, false);

  return y;
}

std::vector<real1> QuantizedLinear::forward_on_cpu(const std::vector<real1> &x,
                                                   const tcapint &rows) const {
  std::vector<real1> y(rows * out_features);
  cpu_matmul(rotate_input(x.data(), rows), rows, y, true);

  return y;
}

void QuantizedLinear::cpu_matmul(const std::vector<real1> &x,
                                 const tcapint &rows, std::vector<real1> &y,
                                 const bool &is_parallel) const {
  const size_t width = blocks * BLOCK;

  auto run = [&](const tcapint begin, const tcapint end) {
    std::vector<int8_t> unpacked((bits == 4) ? width : 0U);
    for (tcapint n = begin; n < end; ++n) {
      const int8_t *c = codes.data() + n * column_bytes();
      if (bits == 4) {
        unpack_nibbles(c, width >> 1U, unpacked.data());
        c = unpacked.data();
      }
      dot_column(c, scales.data() + n * blocks, x.data(), rows, blocks,
                 y.data() + n * rows);
    }
  };

  if (is_parallel) {
    for_columns(rows * width * out_features, run);
  } else {
    run(0U, out_features);
  }
}

#if ENABLE_GPU
bool QuantizedLinear::load_gpu() {
  if (code_buffer) {
    return true;
  }
  if (!is_gpu_allowed) {
    return false;
  }

  try {
    dev = OCLEngine::Instance().GetWeedDevice(-1);
    // Leave some memory for everything else. (Many drivers don't refuse to go
    // over the limit: they fail later, or move memory back and forth, which is
    // far slower than the CPU.)
    const size_t bytes = codes.size() + sizeof(real1) * scales.size();
    const size_t limit = dev->device_context->GetGlobalAllocLimit();
    if ((OCLEngine::Instance().GetActiveAllocSize(-1) + bytes) >
        (limit - limit / 12U)) {
      static bool is_reported = false;
      if (!is_reported) {
        is_reported = true;
        std::cout << "The GPU is full, so the rest of the quantized matrices "
                     "stay on the CPU."
                  << std::endl;
      }
      is_gpu_allowed = false;
      return false;
    }
    dev->AddAlloc(bytes);
    reservation = std::shared_ptr<GpuDevice>(
        dev.get(), [d = dev, bytes](GpuDevice *) { d->SubtractAlloc(bytes); });
    // On the GPU, neighboring columns are processed together, so interleave
    // them: [out_features, 32-bit words] and [out_features, blocks].
    const size_t col_bytes = column_bytes();
    const size_t words = col_bytes >> 2U;
    const size_t code_count = words * out_features;
    const size_t scale_count = blocks * out_features;
    // (Not std::vector, which would first fill all of this with zeros, on one
    // thread.)
    const std::unique_ptr<uint32_t[]> c(new uint32_t[code_count]);
    const std::unique_ptr<real1[]> s(new real1[scale_count]);
    // Work on small tiles, since every step in one of the two directions is far
    // away in memory.
    constexpr size_t COLUMNS = 64U;
    constexpr size_t WORDS = 16U;
    for_columns(code_count << 2U, [&](const tcapint begin, const tcapint end) {
      for (size_t n0 = begin; n0 < end; n0 += COLUMNS) {
        const size_t n1 = std::min(n0 + COLUMNS, (size_t)end);
        for (size_t w0 = 0U; w0 < words; w0 += WORDS) {
          const size_t w1 = std::min(w0 + WORDS, words);
          for (size_t n = n0; n < n1; ++n) {
            const uint8_t *col =
                reinterpret_cast<const uint8_t *>(codes.data()) + n * col_bytes;
            for (size_t w = w0; w < w1; ++w) {
              const uint8_t *p = col + (w << 2U);
              c[n + w * out_features] =
                  (uint32_t)p[0U] | ((uint32_t)p[1U] << 8U) |
                  ((uint32_t)p[2U] << 16U) | ((uint32_t)p[3U] << 24U);
            }
          }
        }
        for (size_t b = 0U; b < blocks; ++b) {
          for (size_t n = n0; n < n1; ++n) {
            s[n + b * out_features] = scales[b + n * blocks];
          }
        }
      }
    });
    tcapint args[2U] = {blocks, (tcapint)bits};
    const cl_mem_flags flags = CL_MEM_COPY_HOST_PTR | CL_MEM_READ_ONLY;
    scale_buffer = dev->MakeBuffer(flags, sizeof(real1) * scale_count, s.get());
    arg_buffer = dev->MakeBuffer(flags, sizeof(args), args);
    code_buffer =
        dev->MakeBuffer(flags, sizeof(uint32_t) * code_count, c.get());
  } catch (const std::exception &e) {
    std::cout << "Can't put a quantized matrix on the GPU, so it stays on the "
                 "CPU: "
              << e.what() << std::endl;
    migrate_cpu();
    is_gpu_allowed = false;
  }

  return !!code_buffer;
}

#endif

void QuantizedLinear::migrate_cpu() {
  // (The matrix always has a copy in general heap.)
#if ENABLE_GPU
  code_buffer = nullptr;
  scale_buffer = nullptr;
  arg_buffer = nullptr;
  reservation = nullptr;
#endif
}
void QuantizedLinear::migrate_gpu() {
#if ENABLE_GPU
  load_gpu();
#endif
}

TensorPtr QuantizedLinear::forward(const TensorPtr x) {
  return forward_quantized(x, {this})[0U];
}

std::vector<TensorPtr>
QuantizedLinear::forward_quantized(const TensorPtr x,
                                   const std::vector<QuantizedLinear *> &l) {
  if (x->requires_grad) {
    throw std::domain_error("QuantizedLinear is only for inference! (Convert "
                            "the weights to full precision, to train them.)");
  }
  if (x->storage->dtype != DType::REAL) {
    throw std::invalid_argument("QuantizedLinear is only for real inputs!");
  }
  for (const QuantizedLinear *q : l) {
    if (x->shape.back() != q->in_features) {
      throw std::invalid_argument("QuantizedLinear input size mismatch!");
    }
  }

  TensorPtr xc;
  const real1 *data = dense_data(x);
  if (!data) {
    xc = Tensor::contiguous(x)->cast(DeviceTag::CPU);
    data = static_cast<CpuRealStorage *>(xc->storage.get())->data.get() +
           xc->offset;
  }
  const tcapint rows = x->get_broadcast_size() / x->shape.back();

  // Collect the rows, padded to whole blocks, and rotate them. (Every matrix
  // has a rotation of its own.)
  std::vector<std::vector<real1>> in(l.size());
  std::vector<std::vector<real1>> out(l.size());
#if ENABLE_GPU
  GpuDevicePtr dev;
  std::vector<GpuDevice::Call> calls;
#endif
  std::vector<size_t> cpu_layers;
  for (size_t i = 0U; i < l.size(); ++i) {
    in[i] = l[i]->rotate_input(data, rows);
    out[i].resize(rows * l[i]->out_features);
#if ENABLE_GPU
    if (l[i]->load_gpu()) {
      dev = l[i]->dev;
      calls.push_back(GpuDevice::Call{
          {l[i]->code_buffer, l[i]->scale_buffer, l[i]->arg_buffer},
          in[i].data(),
          sizeof(real1) * in[i].size(),
          out[i].data(),
          sizeof(real1) * out[i].size(),
          l[i]->out_features,
          rows});
      continue;
    }
#endif
    cpu_layers.push_back(i);
  }
#if ENABLE_GPU
  if (dev) {
    dev->CallAndRead(OCLAPI::OCL_API_MATMUL_QUANTIZED, calls);
  }
#endif
  for (const size_t &i : cpu_layers) {
    l[i]->cpu_matmul(in[i], rows, out[i]);
  }

  std::vector<TensorPtr> results;
  for (size_t i = 0U; i < l.size(); ++i) {
    std::vector<tcapint> shape = x->shape;
    shape.back() = l[i]->out_features;
    // (The result is on the CPU already. If a later step is large enough for
    // the GPU, it will move it.)
    TensorPtr y =
        std::make_shared<Tensor>(out[i], shape, false, DeviceTag::CPU);
    if (l[i]->bias) {
      y = y + l[i]->bias;
    }
    results.push_back(y);
  }

  return results;
}

std::vector<TensorPtr> Linear::forward_many(const TensorPtr x,
                                            const std::vector<LinearPtr> &l) {
  std::vector<QuantizedLinear *> q;
  for (const LinearPtr &m : l) {
    if (m->mtype == QUANTIZED_LINEAR_T) {
      q.push_back(static_cast<QuantizedLinear *>(m.get()));
    }
  }
  if (q.size() == l.size()) {
    return QuantizedLinear::forward_quantized(x, q);
  }

  std::vector<TensorPtr> results;
  for (const LinearPtr &m : l) {
    results.push_back(m->forward(x));
  }

  return results;
}

void QuantizedLinear::save(std::ostream &os) const {
  Module::save(os);
  Serializer::write_tcapint(os, in_features);
  Serializer::write_tcapint(os, out_features);
  Serializer::write_symint(os, (symint)bits);
  Serializer::write_symint(os, (symint)rotation_type);
  os.write(reinterpret_cast<const char *>(&seed), sizeof(uint64_t));
  os.write(reinterpret_cast<const char *>(scales.data()),
           (std::streamsize)(sizeof(real1) * scales.size()));
  os.write(reinterpret_cast<const char *>(codes.data()),
           (std::streamsize)codes.size());
  Serializer::write_bool(os, !!bias);
  if (bias) {
    bias->save(os);
  }
}

LinearPtr QuantizedLinear::load_quantized(std::istream &is) {
  QuantizedLinearPtr l = std::make_shared<QuantizedLinear>();
  Serializer::read_tcapint(is, l->in_features);
  Serializer::read_tcapint(is, l->out_features);
  symint v;
  Serializer::read_symint(is, v);
  l->bits = (int)v;
  Serializer::read_symint(is, v);
  l->rotation_type = (RotationType)v;
  is.read(reinterpret_cast<char *>(&(l->seed)), sizeof(uint64_t));
  l->init();
  l->scales.resize(l->blocks * l->out_features);
  l->codes.resize(l->column_bytes() * l->out_features);
  is.read(reinterpret_cast<char *>(l->scales.data()),
          (std::streamsize)(sizeof(real1) * l->scales.size()));
  is.read(reinterpret_cast<char *>(l->codes.data()),
          (std::streamsize)l->codes.size());
  if (!is) {
    throw std::runtime_error("Unexpected end of file in QuantizedLinear!");
  }
  bool is_bias;
  Serializer::read_bool(is, is_bias);
  if (is_bias) {
    l->bias = Parameter::load(is);
  }

  return l;
}
} // namespace Weed
