// SPDX-License-Identifier: BSD-3-Clause

#include <cstdint>
#include <numeric>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "support/DeviceTest.h"
#include "utest_DEVICE_cpu_kernels.h"

using namespace chrono_compute;

class DEVICE_cpu : public DeviceTest {
  protected:
    const Stream stream = chrono_compute::GetDevice("cpu").GetStream();
};

TEST_F(DEVICE_cpu, runs_every_thread_of_a_grid_once_at_its_position)
{
    constexpr int32_t depth = 30;
    constexpr int32_t height = 40;
    constexpr int32_t width = 64;
    const Array<int32_t, 3> positions = Zeros<int32_t, 3>({depth, height, width}, stream);

    Launch(cpu_test::WritePositions, {width, height, depth}, {positions}, stream);

    std::vector<int32_t> expected;
    for (int32_t z = 0; z < depth; ++z)
        for (int32_t y = 0; y < height; ++y)
            for (int32_t x = 0; x < width; ++x)
                expected.push_back(x + 100 * (y + 100 * z));
    EXPECT_EQ(positions.List(stream), expected);
}

TEST_F(DEVICE_cpu, reports_a_stray_write_and_leaves_memory_past_the_view_alone)
{
    const Array<int32_t> values(std::vector<int32_t>{0, 1, 2, 3}, stream);
    const AnyArray first_three = static_cast<const AnyArray&>(values)[{ArraySlice{0, 3}}];

    Launch(
        cpu_test::WritePastTheEnd,
        {3, 1, 1},
        {{{first_three.GetPtr()}, {3}, {sizeof(int32_t)}}},
        stream
    );

    try
    {
        stream.Synchronize();
        FAIL() << "The stray write went unreported";
    }
    catch (const IndexError& error)
    {
        EXPECT_STREQ(error.what(), "WritePastTheEnd indexed axis 0 at 3, outside its extent of 3");
    }
    EXPECT_EQ(values.List(stream), (std::vector<int32_t>{0, 7, 7, 3}));
}

TEST_F(DEVICE_cpu, exchanges_arrays_with_the_default_device)
{
    std::vector<float> values(100000);
    std::iota(values.begin(), values.end(), 0.5f);
    const Array<float> there(values, GetStream());

    const Array<float> here(static_cast<const AnyArray&>(there).To(stream));
    const Array<float> back(static_cast<const AnyArray&>(here).To(GetStream()));

    EXPECT_EQ(here.List(stream), values);
    EXPECT_EQ(back.List(GetStream()), values);
}

TEST_F(DEVICE_cpu, fills_ranges_with_patterns_of_any_size)
{
    const std::vector<uint8_t> pattern = {1, 2, 3};
    constexpr size_t offset = 5;
    constexpr size_t size = 600001;
    const Array<uint8_t> bytes = Zeros<uint8_t>({static_cast<int32_t>(size + 2 * offset)}, stream);

    bytes.GetBuffer().Fill(offset, size, pattern.data(), pattern.size(), stream);

    std::vector<uint8_t> expected(size + 2 * offset, 0);
    for (size_t index = 0; index < size; ++index)
        expected[offset + index] = pattern[index % pattern.size()];
    EXPECT_EQ(bytes.List(stream), expected);
}
