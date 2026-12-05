// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstddef>
#include <cstdint>
#include <iterator>
#include <optional>
#include <string_view>
#include <type_traits>
#include <utility>

#include <fmt/format.h>

#include "chrono_compute/tensor/kernels/elements.h"
#include "chrono_compute/tensor_export.h"

namespace chrono_compute::tensor {

inline constexpr size_t kDTypeCount = size_t(DType::Float64) + 1;

CHRONO_COMPUTE_TENSOR_API std::string_view DTypeName(DType type);

CHRONO_COMPUTE_TENSOR_API std::string_view DTypeShortName(DType type);

CHRONO_COMPUTE_TENSOR_API std::optional<DType> FindDType(std::string_view name);

template <DType Type, uint32_t Lanes = 1> struct ElementLayout {
    static constexpr DType kType = Type;
    static constexpr uint32_t kLanes = Lanes;
};

template <class T> struct TensorElement;

template <> struct TensorElement<bool> : ElementLayout<DType::Bool> {};
template <> struct TensorElement<int8_t> : ElementLayout<DType::Int8> {};
template <> struct TensorElement<uint8_t> : ElementLayout<DType::UInt8> {};
template <> struct TensorElement<int16_t> : ElementLayout<DType::Int16> {};
template <> struct TensorElement<uint16_t> : ElementLayout<DType::UInt16> {};
template <> struct TensorElement<int32_t> : ElementLayout<DType::Int32> {};
template <> struct TensorElement<uint32_t> : ElementLayout<DType::UInt32> {};
template <> struct TensorElement<int64_t> : ElementLayout<DType::Int64> {};
template <> struct TensorElement<uint64_t> : ElementLayout<DType::UInt64> {};
template <> struct TensorElement<float> : ElementLayout<DType::Float32> {};
template <> struct TensorElement<double> : ElementLayout<DType::Float64> {};

template <class T, class = void> struct IsTensorElement : std::false_type {};

template <class T>
struct IsTensorElement<T, std::void_t<decltype(TensorElement<T>::kType)>> : std::true_type {};

template <class Values>
using ValueType =
    std::remove_cv_t<std::remove_pointer_t<decltype(std::data(std::declval<const Values&>()))>>;

template <class Values> constexpr bool kTensorElements = IsTensorElement<ValueType<Values>>::value;

} // namespace chrono_compute::tensor

template <>
struct fmt::formatter<chrono_compute::tensor::DType> : fmt::formatter<fmt::string_view> {
    auto format(chrono_compute::tensor::DType type, fmt::format_context& context) const {
        const std::string_view name = chrono_compute::tensor::DTypeName(type);
        return fmt::formatter<fmt::string_view>::format({name.data(), name.size()}, context);
    }
};
