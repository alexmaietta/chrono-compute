// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "chrono_compute/device/kernels/shared.h"

namespace chrono_compute::tensor {

CHRONO_COMPUTE_ENUM(DType){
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

CHRONO_COMPUTE_CONSTEXPR uint DTypeBytes(DType type) {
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
        default:
            return 8;
    }
}

CHRONO_COMPUTE_CONSTEXPR bool IsFloat(DType type) {
    return type == DType::Float16 || type == DType::BFloat16 || type == DType::Float32 ||
           type == DType::Float64;
}

CHRONO_COMPUTE_CONSTEXPR bool IsInteger(DType type) {
    return !IsFloat(type) && type != DType::Bool;
}

CHRONO_COMPUTE_CONSTEXPR bool IsSigned(DType type) {
    return IsFloat(type) || type == DType::Int8 || type == DType::Int16 || type == DType::Int32 ||
           type == DType::Int64;
}

} // namespace chrono_compute::tensor
