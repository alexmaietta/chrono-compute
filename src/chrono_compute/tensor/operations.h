// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstddef>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#include "chrono_compute/device/device.h"
#include "chrono_compute/device/execution/operation.h"
#include "chrono_compute/device/execution/queue.h"
#include "chrono_compute/tensor/tensor.h"
#include "chrono_compute/tensor_export.h"
#include "chrono_compute/util/span.h"

namespace chrono_compute::tensor {

CHRONO_COMPUTE_TENSOR_API Tensor Zeros(device::Device& device, DType type, Axes shape,
                                       std::string label = {});

CHRONO_COMPUTE_TENSOR_API Tensor Zeros(DType type, Axes shape, std::string label = {});

CHRONO_COMPUTE_TENSOR_API Tensor ZerosLike(const Tensor& tensor, std::string label = {});

CHRONO_COMPUTE_TENSOR_API Tensor FromHost(device::Device& device, DType type,
                                          util::Span<const std::byte> bytes, Axes shape,
                                          std::string label = {});

CHRONO_COMPUTE_TENSOR_API Tensor FromHost(DType type, util::Span<const std::byte> bytes, Axes shape,
                                          std::string label = {});

template <class T> constexpr DType HostType() {
    if constexpr (IsTensorElement<T>::value) {
        return TensorElement<T>::kType;
    } else {
        return DType::UInt8;
    }
}

template <class T> Axes HostShape(size_t count) {
    if constexpr (IsTensorElement<T>::value) {
        if (TensorElement<T>::kLanes == 1) {
            return {int64_t(count)};
        }
        return {int64_t(count), int64_t(TensorElement<T>::kLanes)};
    } else {
        return {int64_t(count), int64_t(sizeof(T))};
    }
}

template <class Values>
Tensor FromHost(device::Device& device, const Values& values, std::string label = {}) {
    using T = ValueType<Values>;
    return FromHost(device, HostType<T>(), values, HostShape<T>(std::size(values)),
                    std::move(label));
}

template <class Values> Tensor FromHost(const Values& values, std::string label = {}) {
    using T = ValueType<Values>;
    return FromHost(HostType<T>(), values, HostShape<T>(std::size(values)), std::move(label));
}

CHRONO_COMPUTE_TENSOR_API Tensor Borrow(device::Device& device, DType type,
                                        util::Span<std::byte> memory, Axes shape,
                                        std::shared_ptr<void> keep = {});

CHRONO_COMPUTE_TENSOR_API Tensor Borrow(device::Device& device, DType type,
                                        util::Span<std::byte> memory, Layout layout,
                                        std::shared_ptr<void> keep = {});

CHRONO_COMPUTE_TENSOR_API Tensor Borrow(DType type, util::Span<std::byte> memory, Axes shape,
                                        std::shared_ptr<void> keep = {});

CHRONO_COMPUTE_TENSOR_API Tensor Borrow(DType type, util::Span<std::byte> memory, Layout layout,
                                        std::shared_ptr<void> keep = {});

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
Convert(device::CommandQueue& queue, const Tensor& destination, const Tensor& source);

CHRONO_COMPUTE_TENSOR_API device::Operation Convert(const Tensor& destination,
                                                    const Tensor& source);

CHRONO_COMPUTE_TENSOR_API Tensor AsType(device::CommandQueue& queue, const Tensor& source,
                                        DType type);

CHRONO_COMPUTE_TENSOR_API Tensor AsType(const Tensor& source, DType type);

CHRONO_COMPUTE_TENSOR_API device::Operation
Fill(device::CommandQueue& queue, const Tensor& destination, util::Span<const std::byte> element);

CHRONO_COMPUTE_TENSOR_API device::Operation Fill(const Tensor& destination,
                                                 util::Span<const std::byte> element);

template <class T, class = std::enable_if_t<IsTensorElement<T>::value>>
device::Operation Fill(device::CommandQueue& queue, const Tensor& destination, T value) {
    destination.RequireElement(TensorElement<T>::kType, 1);
    return Fill(queue, destination,
                util::Span<const std::byte>(reinterpret_cast<const std::byte*>(&value), sizeof(T)));
}

template <class T, class = std::enable_if_t<IsTensorElement<T>::value>>
device::Operation Fill(const Tensor& destination, T value) {
    destination.RequireElement(TensorElement<T>::kType, 1);
    return Fill(destination,
                util::Span<const std::byte>(reinterpret_cast<const std::byte*>(&value), sizeof(T)));
}

CHRONO_COMPUTE_TENSOR_API Tensor Contiguous(device::CommandQueue& queue, const Tensor& source);

CHRONO_COMPUTE_TENSOR_API Tensor Contiguous(const Tensor& source);

CHRONO_COMPUTE_TENSOR_API Tensor Clone(device::CommandQueue& queue, const Tensor& source);

CHRONO_COMPUTE_TENSOR_API Tensor Clone(const Tensor& source);

} // namespace chrono_compute::tensor
