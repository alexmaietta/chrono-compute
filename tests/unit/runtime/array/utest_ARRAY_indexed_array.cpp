// SPDX-License-Identifier: BSD-3-Clause

#include <cstdint>
#include <numeric>
#include <optional>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/array/AnyArray.h"
#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/array/IndexedArray.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Capture.h"
#include "support/DeviceTest.h"

using namespace chrono_compute;

using ARRAY_indexed_array = DeviceTest;

namespace {

constexpr int32_t rows = 3;
constexpr int32_t columns = 4;

AnyArray CountUpGrid(const Stream& stream)
{
    std::vector<int32_t> values(rows * columns);
    std::iota(values.begin(), values.end(), 0);
    const Array<int32_t> flat(values, stream);
    return AnyArray(flat.GetBuffer(), dtype_for<int32_t>, {rows, columns});
}

AnyArray MakeIndices(const std::vector<int32_t>& indices, const Stream& stream)
{
    return Array<int32_t>(indices, stream);
}

std::vector<int32_t> ListValues(const AnyArray& array, const Stream& stream)
{
    std::vector<int32_t> values(array.GetSize());
    array.Read(0, values.data(), values.size(), stream);
    return values;
}

}  // namespace

TEST_F(ARRAY_indexed_array, gathers_the_selected_rows_and_columns)
{
    const Stream stream = GetStream();
    const AnyArray grid = CountUpGrid(stream);
    const IndexedArray corners(
        grid, {MakeIndices({2, 0}, stream), MakeIndices({3, 0}, stream)}, stream
    );
    const IndexedArray picked_rows(grid, {MakeIndices({1, 1}, stream)}, stream);

    EXPECT_EQ(corners.GetShape(), (std::vector<int32_t>{2, 2}));
    EXPECT_EQ(ListValues(corners.Contiguous(stream), stream), (std::vector<int32_t>{11, 8, 3, 0}));
    EXPECT_EQ(picked_rows.GetShape(), (std::vector<int32_t>{2, columns}));
    EXPECT_EQ(
        ListValues(picked_rows.Contiguous(stream), stream),
        (std::vector<int32_t>{4, 5, 6, 7, 4, 5, 6, 7})
    );
}

TEST_F(ARRAY_indexed_array, scatters_fills_and_assignments_through_its_indices)
{
    const Stream stream = GetStream();
    const AnyArray grid = CountUpGrid(stream);
    const IndexedArray last_column(grid, {std::nullopt, MakeIndices({3}, stream)}, stream);
    const IndexedArray first_row(grid, {MakeIndices({0}, stream)}, stream);
    const int32_t marker = -1;

    last_column.Fill(&marker, stream);
    first_row.Assign(AnyArray(Array<int32_t>({9, 9, 9, 9}, stream)).Reshape({1, columns}), stream);

    EXPECT_EQ(
        ListValues(grid, stream), (std::vector<int32_t>{9, 9, 9, 9, 4, 5, 6, -1, 8, 9, 10, -1})
    );
}

TEST_F(ARRAY_indexed_array, replays_a_captured_gather_like_an_eager_one)
{
    const Stream stream(GetDevice());
    const AnyArray grid = CountUpGrid(stream);
    const IndexedArray diagonal_corners(
        grid, {MakeIndices({0, 2}, stream), MakeIndices({0, 3}, stream)}, stream
    );
    const AnyArray replayed = Zeros({2, 2}, dtype_for<int32_t>, stream);

    CaptureBegin(stream);
    Copy(replayed, diagonal_corners.Contiguous(stream), stream);
    const Graph graph = CaptureEnd(stream);

    grid.Fill(&columns, stream);
    CaptureLaunch(graph, stream);

    EXPECT_EQ(
        ListValues(replayed, stream), ListValues(diagonal_corners.Contiguous(stream), stream)
    );
}

TEST_F(ARRAY_indexed_array, rejects_index_arrays_that_are_not_one_dimensional_int32)
{
    const Stream stream = GetStream();
    const AnyArray grid = CountUpGrid(stream);
    const AnyArray floats = Array<float>({0.0f}, stream);
    const AnyArray one = MakeIndices({0}, stream);

    EXPECT_THROW(IndexedArray(grid, {floats}, stream), ArgumentError);
    EXPECT_THROW(IndexedArray(grid, {grid}, stream), ArgumentError);
    EXPECT_THROW(IndexedArray(grid, {one, one, one}, stream), ArgumentError);
    EXPECT_THROW(IndexedArray(grid, {one}, stream).Assign(grid, stream), ArgumentError);
}
