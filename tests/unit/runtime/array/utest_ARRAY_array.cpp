// SPDX-License-Identifier: BSD-3-Clause

#include <array>
#include <cstdint>
#include <numeric>
#include <optional>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "support/DeviceTest.h"
#include "utest_ARRAY_array_kernels.h"

using namespace chrono_compute;

namespace {

using ARRAY_array = DeviceTest;

struct Rgb {
    uint8_t red;
    uint8_t green;
    uint8_t blue;
};

struct LongRecord {
    std::array<uint8_t, 34> bytes;
};

void ExpectAllEqual(const std::vector<Vec3>& values, const Vec3& expected)
{
    for (const Vec3& value : values)
    {
        EXPECT_EQ(value.x, expected.x);
        EXPECT_EQ(value.y, expected.y);
        EXPECT_EQ(value.z, expected.z);
    }
}

}  // namespace

TEST_F(ARRAY_array, round_trips_host_values)
{
    const std::vector<float> values = {1.5f, -2.0f, 3.25f};
    const Array<float> array(values, GetStream());

    EXPECT_EQ(array.GetSize(), values.size());
    EXPECT_EQ(array.List(GetStream()), values);
}

TEST_F(ARRAY_array, uploads_a_shape_and_reads_one_item)
{
    const Array<int32_t, 2> grid({1, 2, 3, 4, 5, 6}, {2, 3}, GetStream());

    EXPECT_EQ(AnyArray(grid).GetShape(), (std::vector<int32_t>{2, 3}));
    EXPECT_EQ(Array<int32_t>(AnyArray(grid).Flatten()).ReadItem(GetStream(), 4), 5);
    EXPECT_THROW((Array<int32_t, 2>({1, 2, 3}, {2, 3}, GetStream())), ArgumentError);
    EXPECT_THROW(Array<int32_t>({1, 2}, GetStream()).ReadItem(GetStream(), 2), ArgumentError);
}

TEST_F(ARRAY_array, creates_zeros_ones_and_full_arrays)
{
    EXPECT_EQ(Zeros<int32_t>({5}, GetStream()).List(GetStream()), std::vector<int32_t>(5, 0));
    EXPECT_EQ(Ones<float>({5}, GetStream()).List(GetStream()), std::vector<float>(5, 1.0f));
    EXPECT_EQ(Full<uint32_t>({5}, 7u, GetStream()).List(GetStream()), std::vector<uint32_t>(5, 7u));
}

TEST_F(ARRAY_array, fills_vector_elements_component_by_component)
{
    ExpectAllEqual(
        Full<Vec3>({4}, {1.0f, 2.0f, 3.0f}, GetStream()).List(GetStream()), {1.0f, 2.0f, 3.0f}
    );
    ExpectAllEqual(Ones<Vec3>({4}, GetStream()).List(GetStream()), {1.0f, 1.0f, 1.0f});
}

TEST_F(ARRAY_array, fills_elements_smaller_than_four_bytes)
{
    EXPECT_EQ(Full<uint8_t>({7}, 5, GetStream()).List(GetStream()), std::vector<uint8_t>(7, 5));
    EXPECT_EQ(
        Full<uint16_t>({6}, 0xabcd, GetStream()).List(GetStream()), std::vector<uint16_t>(6, 0xabcd)
    );

    for (const Rgb& color : Full<Rgb>({5}, {1, 2, 3}, GetStream()).List(GetStream()))
    {
        EXPECT_EQ(color.red, 1);
        EXPECT_EQ(color.green, 2);
        EXPECT_EQ(color.blue, 3);
    }
}

TEST_F(ARRAY_array, fills_values_that_repeat_past_sixty_four_bytes)
{
    LongRecord record = {};
    std::iota(record.bytes.begin(), record.bytes.end(), uint8_t{1});

    for (const LongRecord& filled : Full<LongRecord>({3}, record, GetStream()).List(GetStream()))
        EXPECT_EQ(filled.bytes, record.bytes);
}

TEST_F(ARRAY_array, zero_and_fill_overwrite_existing_values)
{
    Array<int32_t> array({1, 2, 3}, GetStream());

    array.Fill(9, GetStream());
    EXPECT_EQ(array.List(GetStream()), (std::vector<int32_t>{9, 9, 9}));

    array.Zero(GetStream());
    EXPECT_EQ(array.List(GetStream()), (std::vector<int32_t>{0, 0, 0}));
}

TEST_F(ARRAY_array, copies_a_range_or_the_whole_source)
{
    const Array<int32_t> source({1, 2, 3, 4}, GetStream());
    Array<int32_t> target = Zeros<int32_t>({6}, GetStream());

    Copy(target, source, GetStream(), 1, 2, 2);
    EXPECT_EQ(target.List(GetStream()), (std::vector<int32_t>{0, 3, 4, 0, 0, 0}));

    Copy(target, source, GetStream(), 2);
    EXPECT_EQ(target.List(GetStream()), (std::vector<int32_t>{0, 3, 1, 2, 3, 4}));
}

TEST_F(ARRAY_array, copies_between_host_vectors_and_arrays)
{
    Array<int32_t> array = Zeros<int32_t>({4}, GetStream());

    Copy(array, std::vector<int32_t>{7, 8, 9}, GetStream(), 1, 1, 2);
    EXPECT_EQ(array.List(GetStream()), (std::vector<int32_t>{0, 8, 9, 0}));

    std::vector<int32_t> values(3, -1);
    Copy(values, array, GetStream(), 0, 1, 2);
    EXPECT_EQ(values, (std::vector<int32_t>{8, 9, -1}));
}

TEST_F(ARRAY_array, copies_nothing_for_a_count_of_zero)
{
    const Array<int32_t> source({1, 2}, GetStream());
    const Array<int32_t> target({7, 8}, GetStream());
    std::vector<int32_t> values = {5, 6};

    Copy(target, source, GetStream(), 0, 0, 0);
    Copy(target, values, GetStream(), 0, 0, 0);
    Copy(values, source, GetStream(), 0, 0, 0);

    EXPECT_EQ(target.List(GetStream()), (std::vector<int32_t>{7, 8}));
    EXPECT_EQ(values, (std::vector<int32_t>{5, 6}));
}

TEST_F(ARRAY_array, names_both_types_when_an_array_does_not_match)
{
    const AnyArray grid = Empty<double, 2>({2, 3}, GetDevice());

    try
    {
        const Array<float> refused(grid);
        FAIL() << "The array took elements of another type";
    }
    catch (const ArgumentError& error)
    {
        EXPECT_STREQ(error.what(), "Expected a 1D float32 array, not a 2D float64 array");
    }
}

TEST_F(ARRAY_array, creates_arrays_shaped_like_another)
{
    const Array<float, 2> source = Empty<float, 2>({2, 3}, GetDevice());
    EXPECT_EQ(Empty<float>(source.GetShape(), GetDevice()).GetShape(), source.GetShape());
    EXPECT_EQ(Zeros<float>(source.GetShape(), GetStream()).GetShape(), source.GetShape());

    EXPECT_EQ(EmptyLike(source).GetShape(), source.GetShape());
    EXPECT_EQ(ZerosLike(source, GetStream()).List(GetStream()), std::vector<float>(6, 0.0f));
    EXPECT_EQ(OnesLike(source, GetStream()).List(GetStream()), std::vector<float>(6, 1.0f));
    EXPECT_EQ(FullLike(source, 4.0f, GetStream()).List(GetStream()), std::vector<float>(6, 4.0f));
}

TEST_F(ARRAY_array, holds_and_copies_zero_elements)
{
    const Array<float> empty(std::vector<float>{}, GetStream());
    Array<int32_t, 2> no_columns = Zeros<int32_t, 2>({3, 0}, GetStream());

    EXPECT_EQ(empty.GetSize(), 0u);
    EXPECT_TRUE(Clone(empty, GetStream()).List(GetStream()).empty());
    EXPECT_TRUE(no_columns.List(GetStream()).empty());

    no_columns.Fill(1, GetStream());
    Copy(no_columns, ZerosLike(no_columns, GetStream()), GetStream());
}

TEST_F(ARRAY_array, clone_owns_separate_memory)
{
    Array<int32_t> original({1, 2}, GetStream());
    const Array<int32_t> clone = Clone(original, GetStream());

    original.Zero(GetStream());
    EXPECT_EQ(clone.List(GetStream()), (std::vector<int32_t>{1, 2}));
}

TEST_F(ARRAY_array, reports_shape_size_and_byte_strides)
{
    const Array<float, 3> grid = Empty<float, 3>({2, 3, 4}, GetDevice());

    EXPECT_EQ(grid.GetShape(), (std::array<int32_t, 3>{2, 3, 4}));
    EXPECT_EQ(grid.GetStrides(), (std::array<int32_t, 3>{48, 16, 4}));
    EXPECT_EQ(grid.GetSize(), 24u);
}

TEST_F(ARRAY_array, slices_rows_as_views_that_share_memory)
{
    const Array<int32_t> values(std::vector<int32_t>{0, 1, 2, 3, 4, 5}, GetStream());
    const Array<float, 2> grid = Empty<float, 2>({3, 4}, GetDevice());

    Array<int32_t> middle = values[{2, 5}];
    middle.Fill(9, GetStream());
    const Array<float, 2> lower_rows = grid[{1, std::nullopt}];

    EXPECT_EQ(middle.GetShape(), (std::array<int32_t, 1>{3}));
    EXPECT_EQ(middle.GetOffset(), 2 * sizeof(int32_t));
    EXPECT_EQ(values.List(GetStream()), (std::vector<int32_t>{0, 1, 9, 9, 9, 5}));
    EXPECT_EQ(lower_rows.GetShape(), (std::array<int32_t, 2>{2, 4}));
}

TEST_F(ARRAY_array, kernels_take_arrays_and_scalars_as_parameters)
{
    const Array<float> x({1.0f, 2.0f, 3.0f}, GetStream());
    const Array<float> y({10.0f, 20.0f, 30.0f}, GetStream());

    Launch(array_test::Saxpy, {3, 1, 1}, {x, y, 2.0f}, GetStream());
    EXPECT_EQ(y.List(GetStream()), (std::vector<float>{12.0f, 24.0f, 36.0f}));
}

TEST_F(ARRAY_array, kernels_index_two_dimensional_arrays_by_row_and_column)
{
    constexpr int32_t rows = 3;
    constexpr int32_t columns = 5;
    constexpr int32_t row_scale = 100;
    const Array<int32_t, 2> grid = Empty<int32_t, 2>({rows, columns}, GetDevice());

    Launch(array_test::WriteCoordinates, {columns, rows, 1}, {grid}, GetStream());
    const std::vector<int32_t> values = grid.List(GetStream());
    for (int32_t row = 0; row < rows; ++row)
        for (int32_t column = 0; column < columns; ++column)
            EXPECT_EQ(values[row * columns + column], row_scale * row + column);
}

TEST_F(ARRAY_array, kernels_follow_the_strides_of_views)
{
    const Array<float> x({1.0f, 2.0f}, GetStream());
    const Array<float, 2> grid = Zeros<float, 2>({2, 2}, GetStream());
    const AnyArray& untyped = grid;
    const Array<float> column(untyped[{ArraySlice{}, 1}]);

    Launch(array_test::Saxpy, {2, 1, 1}, {x, column, 3.0f}, GetStream());

    EXPECT_EQ(grid.List(GetStream()), (std::vector<float>{0.0f, 3.0f, 0.0f, 6.0f}));
}

TEST_F(ARRAY_array, rejects_assigning_the_wrong_number_of_values)
{
    Array<int32_t> array({1, 2}, GetStream());

    EXPECT_THROW(array.Assign({1, 2, 3}, GetStream()), ArgumentError);
}

TEST_F(ARRAY_array, rejects_negative_extents)
{
    EXPECT_THROW((Empty<float, 2>({2, -1}, GetDevice())), ArgumentError);
}

TEST_F(ARRAY_array, rejects_copies_past_the_end)
{
    const Array<int32_t> source({1, 2}, GetStream());
    Array<int32_t> target({0, 0}, GetStream());

    EXPECT_THROW(Copy(target, source, GetStream(), 1), ArgumentError);
    EXPECT_THROW(Copy(target, source, GetStream(), 0, 1), ArgumentError);
}

TEST_F(ARRAY_array, rejects_host_copies_past_either_end)
{
    Array<int32_t> array({0, 0}, GetStream());
    std::vector<int32_t> values = {1, 2};

    EXPECT_THROW(Copy(array, values, GetStream(), 1), ArgumentError);
    EXPECT_THROW(Copy(array, values, GetStream(), 0, 1, 2), ArgumentError);
    EXPECT_THROW(Copy(values, array, GetStream(), 0, 1), ArgumentError);
}
