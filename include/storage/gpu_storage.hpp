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

#include "devices/gpu_device.hpp"
#include "storage/typed_storage.hpp"

#if !ENABLE_GPU
#error GPU files were included without either OpenCL and CUDA enabled.
#endif

namespace Weed {
/**
 * GPU-accessible storage
 */
template <typename T> struct GpuStorage : TypedStorage<T> {
  std::unique_ptr<T[], void (*)(T *)> data;
  GpuDevicePtr dev;
  BufferPtr buffer;

  GpuStorage(const StorageType &stp, const tcapint &n, const int64_t &did,
             const bool &alloc = true)
      : TypedStorage<T>(stp, DeviceTag::GPU, n), data(nullptr, [](T *) {}) {
    dev = OCLEngine::Instance().GetWeedDevice(did);
    AddAlloc(sizeof(T) * TypedStorage<T>::size);
    if (alloc) {
      if (dev->device_context->use_host_mem) {
        data = TypedStorage<T>::Alloc(n);
        buffer = MakeBuffer(n, data.get());
      } else {
        buffer = MakeBuffer(n, nullptr);
      }
    }
  }

  GpuStorage(const StorageType &stp, const std::vector<T> &val,
             const int64_t &did)
      : TypedStorage<T>(stp, DeviceTag::GPU, val.size()),
        data(nullptr, [](T *) {}) {
    dev = OCLEngine::Instance().GetWeedDevice(did);
    AddAlloc(sizeof(T) * TypedStorage<T>::size);
    if (dev->device_context->use_host_mem) {
      data = TypedStorage<T>::Alloc(val.size());
      std::copy(val.begin(), val.end(), data.get());
      buffer = MakeBuffer(val.size(), data.get());
    } else {
      buffer = MakeBuffer(val.size(), (void *)val.data());
    }
  }

  virtual ~GpuStorage() {
    if (data) {
      // The buffer uses "data" as its host memory (CL_MEM_USE_HOST_PTR), but
      // kernel calls are queued and run asynchronously. A queued call keeps
      // the OpenCL buffer object alive, but not this host memory, so every
      // call that might still read or write it has to finish before it is
      // freed. (Otherwise, the kernel uses freed memory, which gives garbage
      // results and corrupts the heap. Temporaries are freed this way all the
      // time, as with the device copy of a gradient in a backward pass.)
      try {
        dev->clFinish();
      } catch (...) {
        // Never throw from a destructor
      }
    }
    SubtractAlloc(sizeof(T) * TypedStorage<T>::size);
  }

  int64_t get_device_id() const override { return dev->deviceID; }

  void AddAlloc(const size_t &sz) { dev->AddAlloc(sz); }
  void SubtractAlloc(const size_t &sz) { dev->SubtractAlloc(sz); }

  BufferPtr MakeBuffer(const tcapint &n, void *d) {
    if (dev->device_context->use_host_mem) {
      if (!d) {
        throw std::invalid_argument(
            "Must supply host pointer to GpuStorage::MakeBuffer if using host "
            "memory!");
      }

      return dev->MakeBuffer(CL_MEM_USE_HOST_PTR | CL_MEM_READ_WRITE,
                             sizeof(T) * n, d);
    }

    if (!d) {
      return dev->MakeBuffer(CL_MEM_READ_WRITE, sizeof(T) * n);
    }

    return dev->MakeBuffer(CL_MEM_COPY_HOST_PTR | CL_MEM_READ_WRITE,
                           sizeof(T) * n, d);
  }

  T operator[](const tcapint &idx) const override = 0;

  void write(const tcapint &idx, const T &val) override {
    throw std::domain_error("Don't use GPU-based Storage::write()!");
  }

  void add(const tcapint &idx, const T &val) override {
    throw std::domain_error("Don't use GPU-based Storage::add()!");
  }

  bool is_gpu() override { return true; }

  StoragePtr gpu(const int64_t &did = -1) override {
    return TypedStorage<T>::get_ptr();
  }
};
} // namespace Weed
