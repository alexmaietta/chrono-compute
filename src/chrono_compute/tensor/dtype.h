// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string_view>

#include "chrono_compute/tensor_export.h"

namespace chrono_compute::tensor {

enum class DType : uint32_t {
    Bool,
    Int8,
    UInt8,
    Int16,
    UInt16,
    Int32,
    UInt32,
    Int64,
    UInt64,
    Float16,
    BFloat16,
    Float32,
    Float64,
};

inline constexpr size_t kDTypeCount = size_t(DType::Float64) + 1;

constexpr size_t DTypeBytes(DType type) {
    switch (type) {
        case DType::Bool:
        case DType::Int8:
        case DType::UInt8:
            return 1;
        case DType::Int16:
        case DType::UInt16:
        case DType::Float16:
        case DType::BFloat16:
            return 2;
        case DType::Int32:
        case DType::UInt32:
        case DType::Float32:
            return 4;
        case DType::Int64:
        case DType::UInt64:
        case DType::Float64:
            return 8;
    }
    return 0;
}

constexpr bool IsFloat(DType type) {
    return type == DType::Float16 || type == DType::BFloat16 || type == DType::Float32 ||
           type == DType::Float64;
}

constexpr bool IsInteger(DType type) {
    return !IsFloat(type) && type != DType::Bool;
}

constexpr bool IsSigned(DType type) {
    return IsFloat(type) || type == DType::Int8 || type == DType::Int16 || type == DType::Int32 ||
           type == DType::Int64;
}

CHRONO_COMPUTE_TENSOR_API std::string_view DTypeName(DType type);

CHRONO_COMPUTE_TENSOR_API std::string_view DTypeShortName(DType type);

CHRONO_COMPUTE_TENSOR_API std::optional<DType> FindDType(std::string_view name);

} // namespace chrono_compute::tensor
