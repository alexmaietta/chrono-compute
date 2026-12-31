// SPDX-License-Identifier: BSD-3-Clause

#include <algorithm>
#include <cmath>
#include <cstdint>
#include <limits>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Capture.h"
#include "chrono_compute/runtime/utils/Extrema.h"
#include "support/DeviceTest.h"

using namespace chrono_compute;

namespace {

constexpr int32_t several_tiles = 10000;

template <typename T>
std::vector<T> DrawValues(int32_t count)
{
    std::mt19937 generator(5);
    std::uniform_int_distribution<int32_t> draw(-1000, 1000);
    std::vector<T> values;
    for (int32_t i = 0; i < count; ++i)
        values.push_back(static_cast<T>(draw(generator)) * static_cast<T>(1 << 20));
    return values;
}

class UTILS_extrema : public DeviceTest {
  protected:
    template <typename T>
    static T ReadOne(const AnyArray& result)
    {
        return Array<T>(result).List(GetStream())[0];
    }

    template <typename T>
    static void ExpectHostExtrema()
    {
        const std::vector<T> values = DrawValues<T>(several_tiles);
        const Array<T> array(values, GetStream());
        const auto lowest = std::min_element(values.begin(), values.end());
        const auto highest = std::max_element(values.begin(), values.end());

        EXPECT_EQ(ReadOne<T>(utils::ArrayMin(array, GetStream())), *lowest);
        EXPECT_EQ(ReadOne<T>(utils::ArrayMax(array, GetStream())), *highest);
        EXPECT_EQ(
            ReadOne<int32_t>(utils::ArrayArgMin(array, GetStream())), lowest - values.begin()
        );
        EXPECT_EQ(
            ReadOne<int32_t>(utils::ArrayArgMax(array, GetStream())), highest - values.begin()
        );
    }
};

}  // namespace

TEST_F(UTILS_extrema, match_the_host_for_every_kind_of_number)
{
    ExpectHostExtrema<float>();
    ExpectHostExtrema<double>();
    ExpectHostExtrema<int32_t>();
    ExpectHostExtrema<uint32_t>();
    ExpectHostExtrema<int64_t>();
    ExpectHostExtrema<uint64_t>();
}

TEST_F(UTILS_extrema, propagate_nan)
{
    const Array<float> values({1.0f, std::nanf(""), -2.0f}, GetStream());

    EXPECT_TRUE(std::isnan(ReadOne<float>(utils::ArrayMin(values, GetStream()))));
    EXPECT_TRUE(std::isnan(ReadOne<float>(utils::ArrayMax(values, GetStream()))));
}

TEST_F(UTILS_extrema, give_the_identity_and_no_index_without_items)
{
    constexpr float infinity = std::numeric_limits<float>::infinity();
    const Array<float> values({1.0f, 2.0f}, GetStream());
    const Array<int32_t> none({0}, GetStream());

    EXPECT_EQ(ReadOne<float>(utils::ArrayMin(values, GetStream(), none)), infinity);
    EXPECT_EQ(ReadOne<float>(utils::ArrayMax(values, GetStream(), none)), -infinity);
    EXPECT_EQ(ReadOne<int32_t>(utils::ArrayArgMin(values, GetStream(), none)), -1);
}

TEST_F(UTILS_extrema, reduce_along_an_axis)
{
    const AnyArray grid = AnyArray(Array<int32_t>({3, 9, 1, 7, 2, 8}, GetStream())).Reshape({2, 3});

    const AnyArray columns = utils::ArrayMax(grid, GetStream(), std::nullopt, 0);
    const AnyArray rows = utils::ArrayArgMin(grid, GetStream(), std::nullopt, 1);

    EXPECT_EQ(
        Array<int32_t>(columns.Reshape({3})).List(GetStream()), (std::vector<int32_t>{7, 9, 8})
    );
    EXPECT_EQ(Array<int32_t>(rows.Reshape({2})).List(GetStream()), (std::vector<int32_t>{2, 1}));
}

TEST_F(UTILS_extrema, replay_with_a_count_that_changed_on_the_device)
{
    const Stream stream = GetStream();
    const Array<int32_t> values({5, 4, 3, 2}, stream);
    Array<int32_t> count({1}, stream);
    const Array<int32_t> lowest = Zeros<int32_t>({1}, stream);

    CaptureBegin(stream);
    utils::ArrayMin(values, lowest, stream, count);
    const Graph graph = CaptureEnd(stream);
    count.Fill(3, stream);
    CaptureLaunch(graph, stream);

    EXPECT_EQ(lowest.List(stream)[0], 3);
}

TEST_F(UTILS_extrema, reject_outputs_of_another_type)
{
    const Array<float> values({1.0f, 2.0f}, GetStream());
    const Array<float> out = Zeros<float>({1}, GetStream());

    EXPECT_THROW(utils::ArrayArgMin(values, out, GetStream()), ArgumentError);
}
