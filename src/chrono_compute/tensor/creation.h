// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstddef>
#include <iterator>
#include <memory>
#include <string>
#include <type_traits>

#include "chrono_compute/device/device.h"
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
        return TensorElement<T>::type;
    } else {
        return DType::UInt8;
    }
}

template <class T> Axes HostShape(size_t count) {
    if constexpr (IsTensorElement<T>::value) {
        if (TensorElement<T>::lanes == 1) {
            return {int64_t(count)};
        }
        return {int64_t(count), int64_t(TensorElement<T>::lanes)};
    } else {
        return {int64_t(count), int64_t(sizeof(T))};
    }
}

template <class Values>
Tensor FromHost(device::Device& device, const Values& values, std::string label = {}) {
    using T = std::remove_const_t<std::remove_pointer_t<decltype(std::data(values))>>;
    return FromHost(device, HostType<T>(), values, HostShape<T>(std::size(values)),
                    std::move(label));
}

template <class Values> Tensor FromHost(const Values& values, std::string label = {}) {
    using T = std::remove_const_t<std::remove_pointer_t<decltype(std::data(values))>>;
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

} // namespace chrono_compute::tensor
