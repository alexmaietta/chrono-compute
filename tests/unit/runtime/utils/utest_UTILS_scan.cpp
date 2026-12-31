// SPDX-License-Identifier: BSD-3-Clause

#include <array>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <optional>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/utils/Scan.h"
#include "support/DeviceTest.h"

using namespace chrono_compute;

namespace {

using UTILS_scan = DeviceTest;

constexpr int32_t tile_size = 2048;

template <typename T>
std::vector<T> CycleValues(int32_t count)
{
    constexpr int32_t period = 13;
    std::vector<T> values;
    for (int32_t i = 0; i < count; ++i)
        values.push_back(static_cast<T>(i % period - 4));
    return values;
}

template <typename T>
std::vector<T> SumBefore(const std::vector<T>& values)
{
    std::vector<T> sums(values.size());
    std::exclusive_scan(values.begin(), values.end(), sums.begin(), T(0));
    return sums;
}

template <typename T>
std::vector<T> SumThrough(const std::vector<T>& values)
{
    std::vector<T> sums(values.size());
    std::partial_sum(values.begin(), values.end(), sums.begin());
    return sums;
}

class UTILS_scan_sizes : public DeviceTest, public ::testing::WithParamInterface<int32_t> {};

}  // namespace

TEST_P(UTILS_scan_sizes, matches_a_running_sum)
{
    const std::vector<int32_t> integers = CycleValues<int32_t>(GetParam());
    const Array<int32_t> integer_input(integers, GetStream());
    const Array<int32_t> integer_sums = EmptyLike(integer_input);

    utils::ArrayScan(integer_input, integer_sums, GetStream());
    EXPECT_EQ(integer_sums.List(GetStream()), SumThrough(integers));

    utils::ArrayScan(integer_input, integer_sums, GetStream(), utils::ScanKind::Exclusive);
    EXPECT_EQ(integer_sums.List(GetStream()), SumBefore(integers));

    const std::vector<float> floats = CycleValues<float>(GetParam());
    const Array<float> float_input(floats, GetStream());
    const Array<float> float_sums = EmptyLike(float_input);

    utils::ArrayScan(float_input, float_sums, GetStream());
    EXPECT_EQ(float_sums.List(GetStream()), SumThrough(floats));
}

INSTANTIATE_TEST_SUITE_P(
    tiles,
    UTILS_scan_sizes,
    ::testing::Values(0, 1, tile_size, tile_size + 1, tile_size* tile_size + 5)
);

TEST_F(UTILS_scan, sums_64_bit_integers_and_doubles)
{
    const std::vector<int64_t> integers = CycleValues<int64_t>(tile_size + 1);
    const Array<int64_t> integer_input(integers, GetStream());
    const Array<int64_t> integer_sums = EmptyLike(integer_input);

    utils::ArrayScan(integer_input, integer_sums, GetStream(), utils::ScanKind::Exclusive);
    EXPECT_EQ(integer_sums.List(GetStream()), SumBefore(integers));

    const std::vector<double> doubles = CycleValues<double>(tile_size + 1);
    const Array<double> double_input(doubles, GetStream());
    const Array<double> double_sums = EmptyLike(double_input);

    utils::ArrayScan(double_input, double_sums, GetStream());
    EXPECT_EQ(double_sums.List(GetStream()), SumThrough(doubles));
}

TEST_F(UTILS_scan, sums_each_vector_component_on_its_own)
{
    constexpr int32_t vector_count = tile_size + 1;
    constexpr size_t component_count = 3;
    const std::vector<float> components = CycleValues<float>(3 * vector_count);
    const Array<float> flat_input(components, GetStream());
    const Array<Vec3> vectors(flat_input.GetBuffer(), {vector_count});
    const Array<Vec3> sums = EmptyLike(vectors);

    utils::ArrayScan(vectors, sums, GetStream());

    std::vector<float> expected(components.size());
    std::array<float, component_count> running_sums = {};
    for (size_t item = 0; item < components.size(); ++item)
    {
        running_sums[item % component_count] += components[item];
        expected[item] = running_sums[item % component_count];
    }
    const Array<float> flat_sums(sums.GetBuffer(), {3 * vector_count});
    EXPECT_EQ(flat_sums.List(GetStream()), expected);
}

TEST_F(UTILS_scan, scans_one_dimensional_strided_views)
{
    const Array<int32_t> values({1, 100, 2, 100, 3, 100}, GetStream());
    const AnyArray& untyped = values;
    const AnyArray every_other = untyped[{ArraySlice{0, std::nullopt, 2}}];
    const AnyArray grid(values.GetBuffer(), dtype_for<int32_t>, {2, 3});

    utils::ArrayScan(every_other, every_other, GetStream());

    EXPECT_EQ(values.List(GetStream()), (std::vector<int32_t>{1, 100, 3, 100, 6, 100}));
    EXPECT_THROW(utils::ArrayScan(grid.Transpose(), grid.Transpose(), GetStream()), ArgumentError);
}

TEST_F(UTILS_scan, writes_over_its_input)
{
    const std::vector<uint32_t> values = CycleValues<uint32_t>(3 * tile_size);
    const Array<uint32_t> array(values, GetStream());

    utils::ArrayScan(array, array, GetStream());

    EXPECT_EQ(array.List(GetStream()), SumThrough(values));
}

TEST_F(UTILS_scan, repeats_float_sums_bit_for_bit)
{
    const Array<float> input = Full<float>({3 * tile_size}, 0.1f, GetStream());
    const Array<float> first = EmptyLike(input);
    const Array<float> second = EmptyLike(input);

    utils::ArrayScan(input, first, GetStream());
    utils::ArrayScan(input, second, GetStream());

    const std::vector<float> first_sums = first.List(GetStream());
    const std::vector<float> second_sums = second.List(GetStream());
    EXPECT_EQ(
        std::memcmp(first_sums.data(), second_sums.data(), sizeof(float) * first.GetSize()), 0
    );
}

TEST_F(UTILS_scan, rejects_mismatched_or_unsupported_arrays)
{
    const Array<int32_t> integers = Zeros<int32_t>({4}, GetStream());
    const Array<Mat22> matrices = Zeros<Mat22>({4}, GetStream());
    const Array<int8_t> bytes = Zeros<int8_t>({4}, GetStream());

    EXPECT_THROW(
        utils::ArrayScan(integers, Zeros<int32_t>({5}, GetStream()), GetStream()), ArgumentError
    );
    EXPECT_THROW(
        utils::ArrayScan(integers, Zeros<float>({4}, GetStream()), GetStream()), ArgumentError
    );
    EXPECT_THROW(utils::ArrayScan(matrices, matrices, GetStream()), ArgumentError);
    EXPECT_THROW(utils::ArrayScan(bytes, bytes, GetStream()), ArgumentError);
}
