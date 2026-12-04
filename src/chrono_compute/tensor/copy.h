// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstddef>
#include <type_traits>
#include <vector>

#include "chrono_compute/device/execution/operation.h"
#include "chrono_compute/device/execution/queue.h"
#include "chrono_compute/tensor/element.h"
#include "chrono_compute/tensor/tensor.h"
#include "chrono_compute/tensor_export.h"
#include "chrono_compute/util/span.h"

namespace chrono_compute::tensor {

CHRONO_COMPUTE_TENSOR_API device::Operation
Write(device::CommandQueue& queue, const Tensor& destination, util::Span<const std::byte> bytes);

CHRONO_COMPUTE_TENSOR_API device::Operation Write(const Tensor& destination,
                                                  util::Span<const std::byte> bytes);

template <class Values, class = std::enable_if_t<kTensorElements<Values>>>
device::Operation Write(device::CommandQueue& queue, const Tensor& destination,
                        const Values& values) {
    destination.RequireElement<ValueType<Values>>();
    return Write(queue, destination, util::Span<const std::byte>(values));
}

template <class Values, class = std::enable_if_t<kTensorElements<Values>>>
device::Operation Write(const Tensor& destination, const Values& values) {
    destination.RequireElement<ValueType<Values>>();
    return Write(destination, util::Span<const std::byte>(values));
}

CHRONO_COMPUTE_TENSOR_API device::Download ReadAsync(device::CommandQueue& queue,
                                                     const Tensor& source);

CHRONO_COMPUTE_TENSOR_API device::Download ReadAsync(const Tensor& source);

CHRONO_COMPUTE_TENSOR_API device::Operation
ReadAsync(device::CommandQueue& queue, const Tensor& source, util::Span<std::byte> destination);

CHRONO_COMPUTE_TENSOR_API device::Operation ReadAsync(const Tensor& source,
                                                      util::Span<std::byte> destination);

template <class T = std::byte> std::vector<T> Read(const Tensor& source) {
    if constexpr (IsTensorElement<T>::value) {
        source.RequireElement<T>();
    }
    return ReadAsync(source).Values<T>();
}

CHRONO_COMPUTE_TENSOR_API device::Operation Copy(device::CommandQueue& queue,
                                                 const Tensor& destination, const Tensor& source);

CHRONO_COMPUTE_TENSOR_API device::Operation Copy(const Tensor& destination, const Tensor& source);

CHRONO_COMPUTE_TENSOR_API device::Operation
Fill(device::CommandQueue& queue, const Tensor& destination, util::Span<const std::byte> element);

CHRONO_COMPUTE_TENSOR_API device::Operation Fill(const Tensor& destination,
                                                 util::Span<const std::byte> element);

template <class T, class = std::enable_if_t<IsTensorElement<T>::value>>
device::Operation Fill(device::CommandQueue& queue, const Tensor& destination, T value) {
    destination.RequireElement(TensorElement<T>::type, 1);
    return Fill(queue, destination,
                util::Span<const std::byte>(reinterpret_cast<const std::byte*>(&value), sizeof(T)));
}

template <class T, class = std::enable_if_t<IsTensorElement<T>::value>>
device::Operation Fill(const Tensor& destination, T value) {
    destination.RequireElement(TensorElement<T>::type, 1);
    return Fill(destination,
                util::Span<const std::byte>(reinterpret_cast<const std::byte*>(&value), sizeof(T)));
}

CHRONO_COMPUTE_TENSOR_API Tensor Contiguous(device::CommandQueue& queue, const Tensor& source);

CHRONO_COMPUTE_TENSOR_API Tensor Contiguous(const Tensor& source);

CHRONO_COMPUTE_TENSOR_API Tensor Clone(device::CommandQueue& queue, const Tensor& source);

CHRONO_COMPUTE_TENSOR_API Tensor Clone(const Tensor& source);

} // namespace chrono_compute::tensor
