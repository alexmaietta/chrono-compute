// SPDX-License-Identifier: BSD-3-Clause

#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/array/ArrayReadback.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Capture.h"
#include "chrono_compute/runtime/device/Readback.h"
#include "support/DeviceTest.h"

using namespace chrono_compute;

namespace {

using DEVICE_readback = DeviceTest;

}  // namespace

TEST_F(DEVICE_readback, keeps_the_values_from_when_it_was_asked)
{
    Array<int32_t> values({1, 2, 3}, GetStream());

    const ArrayReadback readback = values.ReadAsync(GetStream());
    values.Fill(9, GetStream());

    EXPECT_EQ(readback.List<int32_t>(), (std::vector<int32_t>{1, 2, 3}));
    EXPECT_TRUE(readback.IsComplete());
}

TEST_F(DEVICE_readback, keeps_overlapping_reads_apart)
{
    constexpr int32_t read_count = 8;
    Array<int32_t> value = Zeros<int32_t>({1}, GetStream());

    std::vector<ArrayReadback> readbacks;
    for (int32_t i = 0; i < read_count; ++i)
    {
        value.Fill(i, GetStream());
        readbacks.push_back(value.ReadAsync(GetStream()));
    }

    for (int32_t i = 0; i < read_count; ++i)
        EXPECT_EQ(readbacks[static_cast<size_t>(i)].List<int32_t>()[0], i);
}

TEST_F(DEVICE_readback, reads_strided_and_empty_arrays)
{
    const AnyArray grid = AnyArray(Array<int32_t>({1, 2, 3, 4, 5, 6}, GetStream())).Reshape({2, 3});

    const ArrayReadback columns = grid.Transpose().ReadAsync(GetStream());
    const ArrayReadback empty = Zeros<int32_t>({0}, GetStream()).ReadAsync(GetStream());

    EXPECT_EQ(columns.GetShape(), (std::vector<int32_t>{3, 2}));
    EXPECT_EQ(columns.List<int32_t>(), (std::vector<int32_t>{1, 4, 2, 5, 3, 6}));
    EXPECT_TRUE(empty.List<int32_t>().empty());
}

TEST_F(DEVICE_readback, rejects_captures_ranges_and_other_types)
{
    const Stream stream = GetStream();
    const Array<int32_t> values({1, 2}, stream);
    const Readback bytes = values.GetBuffer().ReadAsync(0, sizeof(int32_t), stream);
    int64_t too_wide = 0;

    EXPECT_THROW(bytes.Read(0, &too_wide, sizeof(too_wide)), Error);
    EXPECT_THROW(values.ReadAsync(stream).List<float>(), Error);
    CaptureBegin(stream);
    EXPECT_THROW(values.ReadAsync(stream), Error);
    CaptureEnd(stream);
}
