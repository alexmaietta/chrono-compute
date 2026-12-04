// SPDX-License-Identifier: BSD-3-Clause
#include <cstddef>
#include <cstdint>
#include <optional>

#include <fmt/format.h>
#include <gtest/gtest.h>

#include "chrono_compute/tensor/axes.h"
#include "chrono_compute/tensor/dtype.h"
#include "chrono_compute/tensor/format.h"
#include "chrono_compute/util/error.h"

namespace chrono_compute::tensor {
namespace {

TEST(DType, NamesParseBackInLongAndShortForm) {
    for (size_t index = 0; index < kDTypeCount; ++index) {
        const DType type = DType(index);
        EXPECT_EQ(FindDType(DTypeName(type)), type) << DTypeName(type);
        EXPECT_EQ(FindDType(DTypeShortName(type)), type) << DTypeShortName(type);
    }
    EXPECT_EQ(DTypeName(DType::BFloat16), "bfloat16");
    EXPECT_EQ(DTypeShortName(DType::UInt16), "u16");
    EXPECT_EQ(FindDType("float"), std::nullopt);
}

TEST(DType, OrdinalsStayFixedForBinaryInterfaces) {
    EXPECT_EQ(uint32_t(DType::Bool), 0u);
    EXPECT_EQ(uint32_t(DType::UInt8), 2u);
    EXPECT_EQ(uint32_t(DType::Int32), 5u);
    EXPECT_EQ(uint32_t(DType::Float16), 9u);
    EXPECT_EQ(uint32_t(DType::Float32), 11u);
    EXPECT_EQ(uint32_t(DType::Float64), 12u);
    EXPECT_EQ(kDTypeCount, 13u);
}

TEST(DType, AnswersSizeAndKind) {
    EXPECT_EQ(DTypeBytes(DType::Bool), 1u);
    EXPECT_EQ(DTypeBytes(DType::BFloat16), 2u);
    EXPECT_EQ(DTypeBytes(DType::Float64), 8u);
    EXPECT_TRUE(IsFloat(DType::Float16));
    EXPECT_TRUE(IsInteger(DType::UInt64));
    EXPECT_FALSE(IsInteger(DType::Bool));
    EXPECT_TRUE(IsSigned(DType::Int8));
    EXPECT_FALSE(IsSigned(DType::UInt32));
}

TEST(DType, FormatsWithAxes) {
    EXPECT_EQ(fmt::format("{} {}", DType::Float32, Axes{2, 3}), "float32 [2, 3]");
    EXPECT_EQ(fmt::format("{}", Axes{}), "[]");
}

TEST(Axes, HoldAtMostEightAxes) {
    Axes axes{1, 2, 3, 4, 5, 6, 7};
    axes.push_back(8);
    EXPECT_EQ(axes.size(), kMaxAxes);
    EXPECT_EQ(axes.back(), 8);
    EXPECT_THROW(axes.push_back(9), util::Error);
    EXPECT_NE(axes, (Axes{1, 2}));
}

} // namespace
} // namespace chrono_compute::tensor
