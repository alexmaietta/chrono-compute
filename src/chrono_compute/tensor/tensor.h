// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstddef>
#include <cstdint>
#include <type_traits>

#include "chrono_compute/device/kernels/ptr.h"
#include "chrono_compute/device/memory/buffer.h"
#include "chrono_compute/tensor/axes.h"
#include "chrono_compute/tensor/dtype.h"
#include "chrono_compute/tensor/element.h"
#include "chrono_compute/tensor/layout.h"
#include "chrono_compute/tensor_export.h"
#include "chrono_compute/util/span.h"

namespace chrono_compute::tensor {

class CHRONO_COMPUTE_TENSOR_API Tensor {
  public:
    Tensor(const device::BufferRange& storage, DType type, Axes shape);
    Tensor(const device::BufferRange& storage, DType type, Layout layout);

    DType Type() const;
    const Axes& Shape() const;
    const Axes& Strides() const;
    size_t Rank() const;
    int64_t Elements() const;
    uint64_t Bytes() const;
    uint64_t Address() const;
    bool IsContiguous() const;
    const device::BufferRange& Storage() const;
    device::Device& GetDevice() const;

    Tensor Select(size_t axis, int64_t index) const;
    Tensor Slice(size_t axis, int64_t begin, int64_t end, int64_t step = 1) const;
    Tensor Reshape(Axes shape) const;
    Tensor Permute(util::Span<const size_t> order) const;
    Tensor Broadcast(Axes shape) const;
    Tensor Reinterpret(DType type) const;

    void RequireElement(DType type, uint32_t lanes) const;

    template <class T> void RequireElement() const {
        RequireElement(TensorElement<T>::type, TensorElement<T>::lanes);
    }

    template <class T> operator device::Ptr<T>() const {
        static_assert(std::is_trivially_copyable_v<T>, "kernels read trivially copyable values");
        if constexpr (IsTensorElement<T>::value) {
            RequireElement<T>();
        } else {
            RequireRecords(sizeof(T));
        }
        RequireFlat(alignof(T));
        return device::Ptr<T>(Address());
    }

  private:
    void FitStorage();
    void RequireAxis(size_t axis) const;
    void RequireRecords(size_t bytes) const;
    void RequireFlat(size_t alignment) const;

    device::BufferRange m_storage;
    DType m_type;
    Layout m_layout;
};

} // namespace chrono_compute::tensor
