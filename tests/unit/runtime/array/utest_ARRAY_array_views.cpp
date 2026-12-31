// SPDX-License-Identifier: BSD-3-Clause

#include <cstdint>
#include <optional>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/array/AnyArray.h"
#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/core/Error.h"
#include "support/CountUpGrid.h"
#include "support/DeviceTest.h"

using namespace chrono_compute;

using ARRAY_array_views = DeviceTest;

TEST_F(ARRAY_array_views, indexes_rows_and_slices_columns_as_views)
{
    const AnyArray grid = CountUpGrid(GetStream());
    const AnyArray row = grid[{1}];
    const AnyArray column = grid[{ArraySlice{}, 2}];

    EXPECT_EQ(row.GetShape(), std::vector<int32_t>{grid_columns});
    EXPECT_EQ(row.GetPtr(), grid.GetPtr() + grid_row_stride);
    EXPECT_TRUE(row.IsContiguous());
    EXPECT_EQ(ListValues(row, GetStream()), (std::vector<int32_t>{4, 5, 6, 7}));

    EXPECT_EQ(column.GetStrides(), std::vector<int32_t>{grid_row_stride});
    EXPECT_FALSE(column.IsContiguous());
    EXPECT_EQ(ListValues(column, GetStream()), (std::vector<int32_t>{2, 6, 10}));
}

TEST_F(ARRAY_array_views, steps_through_axes_and_counts_negative_indices_from_the_end)
{
    const AnyArray grid = CountUpGrid(GetStream());
    const AnyArray corners = grid[{ArraySlice{0, std::nullopt, 2}, ArraySlice{-1, std::nullopt}}];
    const AnyArray last_row_odd_columns = grid[{-1, ArraySlice{1, grid_columns, 2}}];

    EXPECT_EQ(corners.GetShape(), (std::vector<int32_t>{2, 1}));
    EXPECT_EQ(ListValues(corners, GetStream()), (std::vector<int32_t>{3, 11}));
    EXPECT_EQ(ListValues(last_row_odd_columns, GetStream()), (std::vector<int32_t>{9, 11}));
}

TEST_F(ARRAY_array_views, slices_nothing_off_the_end_of_a_column)
{
    const AnyArray grid = CountUpGrid(GetStream());
    const AnyArray column = grid[{ArraySlice{}, 2}];

    EXPECT_EQ((column[{ArraySlice{grid_rows, std::nullopt}}].GetShape()), std::vector<int32_t>{0});
}

TEST_F(ARRAY_array_views, steps_backward_through_axes_with_negative_strides)
{
    const AnyArray grid = CountUpGrid(GetStream());
    const AnyArray flipped =
        grid[{ArraySlice{std::nullopt, std::nullopt, -1}, ArraySlice{3, std::nullopt, -2}}];
    const AnyArray empty = grid[{ArraySlice{1, 1, -1}}];

    EXPECT_EQ(flipped.GetShape(), (std::vector<int32_t>{grid_rows, 2}));
    EXPECT_EQ(
        flipped.GetStrides(),
        (std::vector<int32_t>{-grid_row_stride, -2 * int32_t{sizeof(int32_t)}})
    );
    EXPECT_EQ(ListValues(flipped, GetStream()), (std::vector<int32_t>{11, 9, 7, 5, 3, 1}));
    EXPECT_EQ(empty.GetSize(), 0);
}

TEST_F(ARRAY_array_views, writes_through_reversed_views)
{
    const Stream stream = GetStream();
    const AnyArray grid = CountUpGrid(stream);
    const AnyArray reversed_row = grid[{0, ArraySlice{std::nullopt, std::nullopt, -1}}];
    const Array<int32_t> values(std::vector<int32_t>{10, 20, 30, 40}, stream);

    Copy(reversed_row, values, stream);

    EXPECT_EQ(ListValues(grid[{0}], stream), (std::vector<int32_t>{40, 30, 20, 10}));
}

TEST_F(ARRAY_array_views, rejects_item_indexing_and_slices_outside_an_axis)
{
    const AnyArray grid = CountUpGrid(GetStream());

    EXPECT_THROW((grid[{1, 2}]), ArgumentError);
    EXPECT_THROW((grid[{1, 2, 3}]), ArgumentError);
    EXPECT_THROW((grid[{grid_rows}]), ArgumentError);
    EXPECT_THROW((grid[{ArraySlice{0, grid_rows + 1}}]), ArgumentError);
    EXPECT_THROW((grid[{ArraySlice{2, 1}}]), ArgumentError);
    EXPECT_THROW((grid[{ArraySlice{0, grid_rows, 0}}]), ArgumentError);
    EXPECT_THROW((grid[{ArraySlice{1, 2, -1}}]), ArgumentError);
}

TEST_F(ARRAY_array_views, transposes_axes_without_copying)
{
    const AnyArray grid = CountUpGrid(GetStream());
    const AnyArray transposed = grid.Transpose();

    EXPECT_EQ(transposed.GetPtr(), grid.GetPtr());
    EXPECT_EQ(transposed.GetShape(), (std::vector<int32_t>{grid_columns, grid_rows}));
    EXPECT_EQ(transposed.GetStrides(), (std::vector<int32_t>{sizeof(int32_t), grid_row_stride}));
    EXPECT_EQ(
        ListValues(transposed, GetStream()),
        (std::vector<int32_t>{0, 4, 8, 1, 5, 9, 2, 6, 10, 3, 7, 11})
    );
    EXPECT_TRUE(grid.Transpose(std::vector<int32_t>{0, 1}).IsContiguous());
    EXPECT_THROW(grid.Transpose(std::vector<int32_t>{0, 0}), ArgumentError);
    EXPECT_THROW(grid.Transpose(std::vector<int32_t>{0}), ArgumentError);
}

TEST_F(ARRAY_array_views, writes_through_strided_views_into_the_array_they_view)
{
    const AnyArray grid = CountUpGrid(GetStream());
    const int32_t seven = 7;
    const std::vector<int32_t> column_values = {20, 21, 22};

    grid[{ArraySlice{}, 1}].Fill(&seven, GetStream());
    grid[{ArraySlice{}, 2}].Write(0, column_values.data(), column_values.size(), GetStream());
    grid[{ArraySlice{}, 3}].Zero(GetStream());

    EXPECT_EQ(
        ListValues(grid, GetStream()), (std::vector<int32_t>{0, 7, 20, 0, 4, 7, 21, 0, 8, 7, 22, 0})
    );
}

TEST_F(ARRAY_array_views, reshapes_and_flattens_contiguous_arrays_in_place)
{
    const Stream stream = GetStream();
    const AnyArray grid = CountUpGrid(stream);

    const AnyArray reshaped = grid.Reshape({2, -1});
    const AnyArray flat = grid.Flatten();

    EXPECT_EQ(reshaped.GetShape(), (std::vector<int32_t>{2, 6}));
    EXPECT_EQ(flat.GetShape(), std::vector<int32_t>{grid_rows * grid_columns});
    EXPECT_EQ(reshaped.GetPtr(), grid.GetPtr());
    EXPECT_EQ(ListValues(flat, stream), ListValues(grid, stream));
}

TEST_F(ARRAY_array_views, splits_and_joins_strided_axes_that_stay_regular)
{
    const Stream stream = GetStream();
    const AnyArray grid = CountUpGrid(stream);
    const AnyArray left = grid[{ArraySlice{}, ArraySlice{0, 2}}];
    const AnyArray column = grid[{ArraySlice{}, 2}];

    const AnyArray split = left.Reshape({grid_rows, 1, 2, 1});
    EXPECT_EQ(split.GetPtr(), left.GetPtr());
    EXPECT_EQ(ListValues(split, stream), (std::vector<int32_t>{0, 1, 4, 5, 8, 9}));
    EXPECT_EQ(ListValues(column.Reshape({1, grid_rows}), stream), (std::vector<int32_t>{2, 6, 10}));
    EXPECT_THROW(left.Flatten(), ArgumentError);
}

TEST_F(ARRAY_array_views, splits_the_gradient_of_a_strided_view_with_it)
{
    const AnyArray grid =
        Zeros({grid_rows, grid_columns}, dtype_for<float>, GetStream()).WithGrad(GetStream());
    const AnyArray left = grid[{ArraySlice{}, ArraySlice{0, 2}}];

    const AnyArray split = left.Reshape({grid_rows, 2, 1});

    EXPECT_EQ(split.GetGrad()->GetShape(), split.GetShape());
    EXPECT_EQ(split.GetGrad()->GetPtr(), left.GetGrad()->GetPtr());
}

TEST_F(ARRAY_array_views, rejects_reshapes_of_strided_arrays_and_mismatched_sizes)
{
    const AnyArray grid = CountUpGrid(GetStream());

    EXPECT_THROW(grid.Transpose().Reshape({-1}), ArgumentError);
    EXPECT_THROW(grid.Reshape({5, -1}), ArgumentError);
    EXPECT_THROW(grid.Reshape({-1, -1}), ArgumentError);
}

TEST_F(ARRAY_array_views, views_components_as_scalars_and_back)
{
    const Stream stream = GetStream();
    const AnyArray grid = CountUpGrid(stream);
    const DataType quad = {ScalarType::Int32, ElementKind::Vector, grid_columns};

    const AnyArray quads = grid.View(quad);
    const AnyArray components = quads.View(dtype_for<int32_t>);
    const AnyArray unsigned_grid = grid.View(dtype_for<uint32_t>);

    EXPECT_EQ(quads.GetShape(), std::vector<int32_t>{grid_rows});
    EXPECT_EQ(components.GetShape(), grid.GetShape());
    EXPECT_EQ(components.GetStrides(), grid.GetStrides());
    EXPECT_EQ(unsigned_grid.GetDtype(), dtype_for<uint32_t>);
    EXPECT_EQ(ListValues(components, stream), ListValues(grid, stream));
}

TEST_F(ARRAY_array_views, rejects_views_that_split_components_unevenly)
{
    const AnyArray grid = CountUpGrid(GetStream());

    EXPECT_THROW(grid.View(dtype_for<int64_t>), ArgumentError);
    EXPECT_THROW(grid.View(dtype_for<Vec3>), ArgumentError);
    EXPECT_THROW(grid.Transpose().View(dtype_for<Vec3i>), ArgumentError);
}
