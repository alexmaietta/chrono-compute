// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/tensor/dtype.h"

#include <algorithm>
#include <iterator>

namespace chrono_compute::tensor {
namespace {

struct DTypeNames {
    DType type;
    std::string_view name;
    std::string_view shortName;
};

constexpr DTypeNames kNames[] = {
    {DType::Bool, "bool", "bool"},         {DType::Int8, "int8", "i8"},
    {DType::UInt8, "uint8", "u8"},         {DType::Int16, "int16", "i16"},
    {DType::UInt16, "uint16", "u16"},      {DType::Int32, "int32", "i32"},
    {DType::UInt32, "uint32", "u32"},      {DType::Int64, "int64", "i64"},
    {DType::UInt64, "uint64", "u64"},      {DType::Float16, "float16", "f16"},
    {DType::BFloat16, "bfloat16", "bf16"}, {DType::Float32, "float32", "f32"},
    {DType::Float64, "float64", "f64"},
};

static_assert(std::size(kNames) == kDTypeCount, "every dtype has names");

const DTypeNames& DescribeDType(DType type) {
    return kNames[size_t(type)];
}

} // namespace

std::string_view DTypeName(DType type) {
    return DescribeDType(type).name;
}

std::string_view DTypeShortName(DType type) {
    return DescribeDType(type).shortName;
}

std::optional<DType> FindDType(std::string_view name) {
    const auto found =
        std::find_if(std::begin(kNames), std::end(kNames), [name](const auto& entry) {
            return entry.name == name || entry.shortName == name;
        });
    if (found == std::end(kNames)) {
        return std::nullopt;
    }
    return found->type;
}

} // namespace chrono_compute::tensor
