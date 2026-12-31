// SPDX-License-Identifier: BSD-3-Clause

#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/array/AnyArray.h"
#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/core/Error.h"
#include "support/CountUpGrid.h"
#include "support/DeviceTest.h"

using namespace chrono_compute;

using ARRAY_any_array = DeviceTest;

TEST_F(ARRAY_any_array, shares_memory_with_the_typed_array_it_came_from)
{
    const Array<Vec3> typed = Zeros<Vec3>({4}, GetStream());
    const AnyArray& untyped = typed;

    EXPECT_EQ(untyped.GetPtr(), typed.GetPtr().address);
    EXPECT_EQ(untyped.GetDtype(), dtype_for<Vec3>);
    EXPECT_EQ(untyped.GetShape(), std::vector<int32_t>{4});
    EXPECT_EQ(untyped.GetStrides(), std::vector<int32_t>{12});
}

TEST_F(ARRAY_any_array, fills_every_component_with_one)
{
    const DataType pair = {ScalarType::Float64, ElementKind::Vector, 2};
    const Array<double> values(Ones({3}, pair, GetStream()).GetBuffer(), {6});

    EXPECT_EQ(values.List(GetStream()), std::vector<double>(6, 1.0));
}

TEST_F(ARRAY_any_array, rejects_ones_of_struct_elements)
{
    const DataType record = {ScalarType::UInt8, ElementKind::Struct, 12};

    EXPECT_THROW(Ones({3}, record, GetStream()), ArgumentError);
}

TEST_F(ARRAY_any_array, rejects_typed_views_of_another_dtype_or_rank)
{
    const AnyArray integers = Zeros({2}, dtype_for<int32_t>, GetStream());

    EXPECT_THROW(Array<float>{integers}, ArgumentError);
    EXPECT_THROW((Array<int32_t, 2>{integers}), ArgumentError);
}

TEST_F(ARRAY_any_array, rejects_copies_between_dtypes)
{
    const AnyArray integers = Zeros({2}, dtype_for<int32_t>, GetStream());
    const AnyArray floats = Zeros({2}, dtype_for<float>, GetStream());

    EXPECT_THROW(Copy(floats, integers, GetStream()), ArgumentError);
}

TEST_F(ARRAY_any_array, rejects_shapes_outside_one_to_four_dimensions)
{
    EXPECT_THROW(Empty({}, dtype_for<float>, GetDevice()), ArgumentError);
    EXPECT_THROW(Empty({1, 1, 1, 1, 1}, dtype_for<float>, GetDevice()), ArgumentError);
}

TEST_F(ARRAY_any_array, copies_between_strided_and_contiguous_arrays)
{
    const AnyArray grid = CountUpGrid(GetStream());
    const AnyArray transposed_copy = grid.Transpose().Contiguous(GetStream());

    EXPECT_TRUE(transposed_copy.IsContiguous());
    EXPECT_EQ(ListValues(transposed_copy, GetStream()), ListValues(grid.Transpose(), GetStream()));
    EXPECT_EQ(grid.Contiguous(GetStream()).GetPtr(), grid.GetPtr());

    Copy(grid[{ArraySlice{}, 0}], grid[{ArraySlice{}, 3}], GetStream());
    EXPECT_EQ(ListValues(grid[{ArraySlice{}, 0}], GetStream()), (std::vector<int32_t>{3, 7, 11}));
}

TEST_F(ARRAY_any_array, copies_ranges_of_one_dimensional_views_only)
{
    const AnyArray grid = CountUpGrid(GetStream());

    Copy(grid[{ArraySlice{}, 0}], grid[{ArraySlice{}, 1}], GetStream(), 1, 0, 2);
    EXPECT_EQ(ListValues(grid[{ArraySlice{}, 0}], GetStream()), (std::vector<int32_t>{0, 1, 5}));

    EXPECT_THROW(Copy(grid.Transpose(), grid.Transpose(), GetStream(), 1, 0, 2), ArgumentError);
    EXPECT_THROW(Copy(grid, grid.Transpose(), GetStream()), ArgumentError);
}

TEST_F(ARRAY_any_array, fills_strided_elements_narrower_than_a_word)
{
    const Array<int16_t> shorts = Zeros<int16_t>({6}, GetStream());
    const AnyArray& untyped = shorts;
    const int16_t nine = 9;

    untyped[{ArraySlice{1, std::nullopt, 2}}].Fill(&nine, GetStream());

    EXPECT_EQ(shorts.List(GetStream()), (std::vector<int16_t>{0, 9, 0, 9, 0, 9}));
}

TEST_F(ARRAY_any_array, views_a_buffer_through_strides_and_an_offset)
{
    const Buffer buffer = CountUpGrid(GetStream()).GetBuffer();
    const int32_t element_size = sizeof(int32_t);
    const AnyArray view(
        buffer, dtype_for<int32_t>, {2, 2}, {grid_row_stride, 2 * element_size}, element_size
    );

    EXPECT_EQ(ListValues(view, GetStream()), (std::vector<int32_t>{1, 3, 5, 7}));
    EXPECT_THROW(AnyArray(buffer, dtype_for<int32_t>, {2, 2}, {element_size}), ArgumentError);
    EXPECT_THROW(AnyArray(buffer, dtype_for<int32_t>, {2}, {-element_size}), ArgumentError);
    EXPECT_EQ(
        ListValues(
            AnyArray(buffer, dtype_for<int32_t>, {2}, {-element_size}, element_size), GetStream()
        ),
        (std::vector<int32_t>{1, 0})
    );
    EXPECT_THROW(
        AnyArray(buffer, dtype_for<int32_t>, {grid_rows * grid_columns}, {}, element_size),
        ArgumentError
    );
}

TEST_F(ARRAY_any_array, moves_arrays_to_another_device_only_when_asked)
{
    const std::vector<Device> devices = GetDevices();
    if (devices.size() < 2)
        GTEST_SKIP() << "Needs a second device";

    const Stream here = devices[0].GetStream();
    const Stream there = devices[1].GetStream();
    const AnyArray grid = CountUpGrid(here);

    const AnyArray moved = grid.To(there);
    const AnyArray reversed_columns =
        Clone(grid[{ArraySlice{}, ArraySlice{std::nullopt, std::nullopt, -1}}], there);

    EXPECT_EQ(grid.To(here).GetPtr(), grid.GetPtr());
    EXPECT_EQ(moved.GetDevice(), devices[1]);
    EXPECT_EQ(ListValues(moved, there), ListValues(grid, here));
    EXPECT_EQ(ListValues(reversed_columns, there)[0], grid_columns - 1);
}

TEST_F(ARRAY_any_array, copies_into_strided_views_on_another_device)
{
    const std::vector<Device> devices = GetDevices();
    if (devices.size() < 2)
        GTEST_SKIP() << "Needs a second device";

    const Stream here = devices[0].GetStream();
    const Stream there = devices[1].GetStream();
    const AnyArray source = CountUpGrid(here);
    const AnyArray target = Zeros({grid_columns, grid_rows}, dtype_for<int32_t>, there);

    Copy(target.Transpose(), source, there);

    EXPECT_EQ(ListValues(target, there), ListValues(source.Transpose().Contiguous(here), here));
}
