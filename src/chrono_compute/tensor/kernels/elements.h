// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "chrono_compute/device/kernels/ptr.h"
#include "chrono_compute/device/kernels/shared.h"

#ifndef __SLANG__
#include <cstring>
#endif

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

namespace kernels {

CHRONO_COMPUTE_CONSTANT uint64_t kOneBit = 1;

CHRONO_COMPUTE_ENUM(NumberKind){ Finite, Infinite, NotANumber };

struct Number {
    uint64_t significand;
    int exponent;
    NumberKind kind;
    bool negative;
};

struct FloatFormat {
    uint exponentBits;
    uint fractionBits;
};

CHRONO_COMPUTE_SHARED FloatFormat DescribeFloat(DType type) {
    FloatFormat format;
    format.exponentBits = type == DType::Float16 ? 5u : (type == DType::Float64 ? 11u : 8u);
    format.fractionBits =
        type == DType::Float16
            ? 10u
            : (type == DType::BFloat16 ? 7u : (type == DType::Float32 ? 23u : 52u));
    return format;
}

CHRONO_COMPUTE_SHARED uint64_t LowBits(uint count) {
    return count >= 64u ? ~uint64_t(0) : (kOneBit << count) - kOneBit;
}

CHRONO_COMPUTE_SHARED uint HighestBit(uint64_t value) {
    uint bit = 0;
    uint64_t rest = value;
    for (uint step = 32u; step > 0u; step = step / 2u) {
        if ((rest >> step) != 0) {
            rest = rest >> step;
            bit += step;
        }
    }
    return bit;
}

CHRONO_COMPUTE_SHARED uint64_t RoundShift(uint64_t value, uint shift) {
    if (shift > 64u) {
        return 0;
    }
    const uint64_t kept = shift == 64u ? uint64_t(0) : value >> shift;
    const uint64_t dropped = value & LowBits(shift);
    const uint64_t half = kOneBit << (shift - 1u);
    const bool up = dropped > half || (dropped == half && (kept & kOneBit) != 0);
    return up ? kept + kOneBit : kept;
}

CHRONO_COMPUTE_SHARED Number DecodeFloat(uint64_t bits, FloatFormat format) {
    Number number;
    number.significand = 0;
    number.exponent = 0;
    number.kind = NumberKind::Finite;
    number.negative = ((bits >> (format.exponentBits + format.fractionBits)) & kOneBit) != 0;

    const uint64_t fraction = bits & LowBits(format.fractionBits);
    // NOLINTNEXTLINE(clang-analyzer-core.BitwiseShift)
    const uint64_t field = (bits >> format.fractionBits) & LowBits(format.exponentBits);
    if (field == LowBits(format.exponentBits)) {
        number.kind = fraction == 0 ? NumberKind::Infinite : NumberKind::NotANumber;
        return number;
    }

    const bool normal = field != 0;
    const int bias = int(LowBits(format.exponentBits - 1u));
    number.significand = normal ? fraction | (kOneBit << format.fractionBits) : fraction;
    number.exponent = (normal ? int(field) : 1) - bias - int(format.fractionBits);
    return number;
}

CHRONO_COMPUTE_SHARED Number DecodeInteger(uint64_t bits, DType type) {
    const uint width = DTypeBytes(type) * 8u;
    const uint64_t value = bits & LowBits(width);
    Number number;
    number.exponent = 0;
    number.kind = NumberKind::Finite;
    number.negative = IsSigned(type) && ((value >> (width - 1u)) & kOneBit) != 0;
    number.significand = number.negative ? (~value + kOneBit) & LowBits(width) : value;
    if (type == DType::Bool) {
        number.significand = value != 0 ? kOneBit : uint64_t(0);
    }
    return number;
}

CHRONO_COMPUTE_SHARED uint64_t EncodeFloat(Number number, FloatFormat format) {
    const uint64_t sign =
        number.negative ? kOneBit << (format.exponentBits + format.fractionBits) : uint64_t(0);
    const uint64_t infinity = LowBits(format.exponentBits) << format.fractionBits;
    if (number.kind == NumberKind::NotANumber) {
        return sign | infinity | (kOneBit << (format.fractionBits - 1u));
    }
    if (number.kind == NumberKind::Infinite) {
        return sign | infinity;
    }
    if (number.significand == 0) {
        return sign;
    }

    const int bias = int(LowBits(format.exponentBits - 1u));
    const int lowest = 1 - bias;
    const int top = int(HighestBit(number.significand)) + number.exponent;
    if (top > bias) {
        return sign | infinity;
    }

    const bool normal = top >= lowest;
    const int grid = (normal ? top : lowest) - int(format.fractionBits);
    const int shift = grid - number.exponent;
    // NOLINTBEGIN(clang-analyzer-core.BitwiseShift)
    const uint64_t steps = shift > 0 ? RoundShift(number.significand, uint(shift))
                                     : number.significand << uint(-shift);
    // NOLINTEND(clang-analyzer-core.BitwiseShift)
    const uint64_t offset = normal ? uint64_t(top + bias - 1) << format.fractionBits : uint64_t(0);
    const uint64_t magnitude = offset + steps;
    return sign | (magnitude >= infinity ? infinity : magnitude);
}

CHRONO_COMPUTE_SHARED uint64_t EncodeInteger(Number number, DType type) {
    if (type == DType::Bool) {
        const bool zero = number.kind == NumberKind::Finite && number.significand == 0;
        return zero ? uint64_t(0) : kOneBit;
    }
    if (number.kind == NumberKind::NotANumber) {
        return 0;
    }

    const uint width = DTypeBytes(type) * 8u;
    const uint64_t largest = IsSigned(type) ? LowBits(width - 1u) : LowBits(width);
    const uint64_t smallest = IsSigned(type) ? largest + kOneBit : uint64_t(0);
    const uint64_t limit = number.negative ? smallest : largest;

    uint64_t magnitude = limit;
    if (number.kind == NumberKind::Finite && number.exponent < 0) {
        magnitude =
            -number.exponent >= 64 ? uint64_t(0) : number.significand >> uint(-number.exponent);
    } else if (number.kind == NumberKind::Finite && number.exponent < 64 &&
               number.significand <= (~uint64_t(0) >> uint(number.exponent))) {
        magnitude = number.significand << uint(number.exponent);
    }
    magnitude = magnitude < limit ? magnitude : limit;
    const uint64_t value = number.negative ? ~magnitude + kOneBit : magnitude;
    return value & LowBits(width);
}

CHRONO_COMPUTE_SHARED uint64_t WrapInteger(uint64_t bits, DType from, DType to) {
    const uint width = DTypeBytes(from) * 8u;
    uint64_t value = bits & LowBits(width);
    const bool extends = IsSigned(from) && width < 64u && ((value >> (width - 1u)) & kOneBit) != 0;
    if (extends) {
        value = value | ~LowBits(width);
    }
    return value & LowBits(DTypeBytes(to) * 8u);
}

CHRONO_COMPUTE_SHARED uint64_t LoadBits(chrono_compute::device::Ptr<uint8_t> data, int64_t index, uint bytes) {
    switch (bytes) {
        case 1u:
            return uint64_t(chrono_compute::device::Load(data, index));
        case 2u:
            return uint64_t(chrono_compute::device::Load(
                chrono_compute::device::Retype<uint16_t>(data), index));
        case 4u:
            return uint64_t(chrono_compute::device::Load(
                chrono_compute::device::Retype<uint32_t>(data), index));
        default:
            return chrono_compute::device::Load(chrono_compute::device::Retype<uint64_t>(data),
                                                index);
    }
}

CHRONO_COMPUTE_SHARED void StoreBits(chrono_compute::device::Ptr<uint8_t> data, int64_t index, uint bytes,
                      uint64_t bits) {
    switch (bytes) {
        case 1u:
            chrono_compute::device::Store(data, index, uint8_t(bits));
            break;
        case 2u:
            chrono_compute::device::Store(chrono_compute::device::Retype<uint16_t>(data), index,
                                          uint16_t(bits));
            break;
        case 4u:
            chrono_compute::device::Store(chrono_compute::device::Retype<uint32_t>(data), index,
                                          uint32_t(bits));
            break;
        default:
            chrono_compute::device::Store(chrono_compute::device::Retype<uint64_t>(data), index,
                                          bits);
            break;
    }
}

#ifdef __SLANG__

float FloatFromBits(uint32_t bits) {
    return asfloat(bits);
}

uint32_t BitsFromFloat(float value) {
    return asuint(value);
}

#else

inline float FloatFromBits(uint32_t bits) {
    float value = 0.0f;
    std::memcpy(&value, &bits, sizeof(value));
    return value;
}

inline uint32_t BitsFromFloat(float value) {
    uint32_t bits = 0;
    std::memcpy(&bits, &value, sizeof(bits));
    return bits;
}

#endif

} // namespace kernels

CHRONO_COMPUTE_SHARED uint64_t ConvertElement(uint64_t bits, DType from, DType to) {
    if (from == to) {
        return bits & kernels::LowBits(DTypeBytes(to) * 8u);
    }
    if (IsInteger(from) && IsInteger(to)) {
        return kernels::WrapInteger(bits, from, to);
    }

    const kernels::Number number = IsFloat(from)
                                       ? kernels::DecodeFloat(bits, kernels::DescribeFloat(from))
                                       : kernels::DecodeInteger(bits, from);
    if (IsFloat(to)) {
        return kernels::EncodeFloat(number, kernels::DescribeFloat(to));
    }
    return kernels::EncodeInteger(number, to);
}

} // namespace chrono_compute::tensor
