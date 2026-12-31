// SPDX-License-Identifier: BSD-3-Clause

#include <cstdint>
#include <numeric>
#include <optional>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/array/AnyArray.h"
#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "support/DeviceTest.h"
#include "utest_TYPES_array_view_kernels.h"

using namespace chrono_compute;

namespace {

using TYPES_array_view = DeviceTest;

constexpr int32_t slabs = 2;
constexpr int32_t rows = 3;
constexpr int32_t columns = 4;

AnyArray CountUpCube(const Stream& stream)
{
    std::vector<float> values(slabs * rows * columns);
    std::iota(values.begin(), values.end(), 0.0f);
    return AnyArray(Array<float>(values, stream)).Reshape({slabs, rows, columns});
}

std::vector<float> WeighLines(const AnyArray& cube, const Stream& stream)
{
    const Array<float, 2> sums = Zeros<float, 2>({slabs, rows}, stream);
    Launch(types_test::WeighLines, {slabs, rows, 1}, {Array<float, 3>(cube), sums}, stream);
    return sums.List(stream);
}

}  // namespace

TEST_F(TYPES_array_view, indexes_leading_axes_into_sub_arrays)
{
    const std::vector<float> sums = WeighLines(CountUpCube(GetStream()), GetStream());

    EXPECT_EQ(sums[0], 0.0f + 2.0f + 6.0f + 12.0f);
    EXPECT_EQ(sums[5], 20.0f + 42.0f + 66.0f + 92.0f);
}

TEST_F(TYPES_array_view, keeps_the_strides_of_the_axes_it_leaves)
{
    const ArraySlice backward = {std::nullopt, std::nullopt, -1};
    const AnyArray reversed_lines =
        CountUpCube(GetStream())[{ArraySlice{}, ArraySlice{}, backward}];

    const std::vector<float> sums = WeighLines(reversed_lines, GetStream());

    EXPECT_EQ(sums[0], 3.0f + 4.0f + 3.0f + 0.0f);
    EXPECT_EQ(sums[5], 23.0f + 44.0f + 63.0f + 80.0f);
}
