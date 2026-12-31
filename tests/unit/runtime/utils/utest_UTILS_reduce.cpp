// SPDX-License-Identifier: BSD-3-Clause

#include <cstdint>
#include <cstring>
#include <numeric>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/autodiff/GradCheck.h"
#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/array/tape/Tape.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Capture.h"
#include "chrono_compute/runtime/utils/Reduce.h"
#include "support/DeviceTest.h"

using namespace chrono_compute;

namespace {

using UTILS_reduce = DeviceTest;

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
T SumValues(const std::vector<T>& values)
{
    T sum = 0;
    for (const T value : values)
        sum += value;
    return sum;
}

AnyArray CountUpGrid(const Stream& stream)
{
    const Array<float> flat(std::vector<float>{0, 1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11}, stream);
    return AnyArray(flat.GetBuffer(), dtype_for<float>, {3, 4});
}

std::vector<float> ListFloats(const AnyArray& array, const Stream& stream)
{
    std::vector<float> values(array.GetSize());
    array.Read(0, values.data(), values.size(), stream);
    return values;
}

}  // namespace

TEST_F(UTILS_reduce, sums_values_spread_over_several_tiles)
{
    const Stream stream = GetStream();
    const std::vector<double> values = CycleValues<double>(3 * tile_size + 5);
    const Array<double> sum = Zeros<double>({1}, stream);

    utils::ArraySum(Array<double>(values, stream), sum, stream);

    EXPECT_EQ(sum.List(stream), std::vector<double>{SumValues(values)});
}

TEST_F(UTILS_reduce, sums_along_each_axis_of_a_grid)
{
    const Stream stream = GetStream();
    const AnyArray grid = CountUpGrid(stream);
    const AnyArray column_sums = Empty({1, 4}, dtype_for<float>, GetDevice());

    utils::ArraySum(grid, column_sums, stream, std::nullopt, 0);
    const AnyArray row_sums = utils::ArraySum(grid, stream, std::nullopt, -1);

    EXPECT_EQ(ListFloats(column_sums, stream), (std::vector<float>{12, 15, 18, 21}));
    EXPECT_EQ(row_sums.GetShape(), (std::vector<int32_t>{3, 1}));
    EXPECT_EQ(ListFloats(row_sums, stream), (std::vector<float>{6, 22, 38}));
}

TEST_F(UTILS_reduce, sums_each_component_of_vectors_on_its_own)
{
    const Stream stream = GetStream();
    const Array<Vec3> points(std::vector<Vec3>{{1, 2, 3}, {4, 5, 6}, {7, 8, 9}}, stream);
    const Array<Vec3> sum = Zeros<Vec3>({1}, stream);

    utils::ArraySum(points, sum, stream);

    const Vec3 total = sum.List(stream)[0];
    EXPECT_EQ(total.x, 12.0f);
    EXPECT_EQ(total.y, 15.0f);
    EXPECT_EQ(total.z, 18.0f);
}

TEST_F(UTILS_reduce, sums_the_first_values_of_a_strided_view_in_row_order)
{
    const Stream stream = GetStream();
    const AnyArray columns = CountUpGrid(stream).Transpose();
    const Array<float> sum = Zeros<float>({1}, stream);

    utils::ArraySum(columns, sum, stream, 5);

    EXPECT_EQ(sum.List(stream), std::vector<float>{0 + 4 + 8 + 1 + 5});
}

TEST_F(UTILS_reduce, writes_sums_into_a_strided_output)
{
    const Stream stream = GetStream();
    const AnyArray grid = CountUpGrid(stream);
    const AnyArray wide = Zeros({3, 2}, dtype_for<float>, stream);
    const AnyArray first_column = wide[{ArraySlice{}, ArraySlice{0, 1}}];

    utils::ArraySum(grid, first_column, stream, std::nullopt, 1);

    EXPECT_EQ(ListFloats(wide, stream), (std::vector<float>{6, 0, 22, 0, 38, 0}));
}

TEST_F(UTILS_reduce, takes_inner_products_of_vectors_along_an_axis)
{
    const Stream stream = GetStream();
    const std::vector<Vec2> values = {{1, 2}, {3, 4}, {5, 6}, {7, 8}};
    const AnyArray a = AnyArray(Array<Vec2>(values, stream).GetBuffer(), dtype_for<Vec2>, {2, 2});
    const AnyArray b = OnesLike(a, stream);
    const AnyArray row_products = Empty({2, 1}, dtype_for<float>, GetDevice());
    const Array<float> total = Zeros<float>({1}, stream);

    utils::ArrayInner(a, b, row_products, stream, std::nullopt, 1);
    utils::ArrayInner(a, a, total, stream);

    EXPECT_EQ(ListFloats(row_products, stream), (std::vector<float>{10, 26}));
    EXPECT_EQ(total.List(stream), std::vector<float>{204});
}

TEST_F(UTILS_reduce, zeroes_the_output_when_counting_no_values)
{
    const Stream stream = GetStream();
    const Array<float> sum = Ones<float>({1}, stream);

    utils::ArraySum(CountUpGrid(stream), sum, stream, 0);

    EXPECT_EQ(sum.List(stream), std::vector<float>{0});
}

TEST_F(UTILS_reduce, replays_with_a_count_that_changed_on_the_device)
{
    const Stream stream(GetDevice());
    const std::vector<double> values = CycleValues<double>(2 * tile_size + 5);
    const Array<double> input(values, stream);
    Array<int32_t> count({1}, stream);
    const Array<double> sum = Ones<double>({1}, stream);
    const Array<double> inner = Ones<double>({1}, stream);

    CaptureBegin(stream);
    utils::ArraySum(input, sum, stream, count);
    utils::ArrayInner(input, input, inner, stream, count);
    const Graph graph = CaptureEnd(stream);

    for (const int32_t counted : {0, 3, tile_size + 1})
    {
        const std::vector<double> kept(values.begin(), values.begin() + counted);
        count.Fill(counted, stream);
        CaptureLaunch(graph, stream);

        EXPECT_EQ(sum.List(stream)[0], SumValues(kept));
        EXPECT_EQ(
            inner.List(stream)[0], std::inner_product(kept.begin(), kept.end(), kept.begin(), 0.0)
        );
    }
}

TEST_F(UTILS_reduce, counts_rows_on_the_device_along_an_axis)
{
    const Stream stream = GetStream();
    const AnyArray grid = CountUpGrid(stream);
    const Array<int32_t> count({2}, stream);

    const AnyArray sums = utils::ArraySum(grid, stream, count, 0);

    EXPECT_EQ(ListFloats(sums, stream), (std::vector<float>{4, 6, 8, 10}));
}

TEST_F(UTILS_reduce, passes_gradients_to_as_many_items_as_the_sum_counted)
{
    const Stream stream = GetStream();
    const AnyArray grid = CountUpGrid(stream).WithGrad(stream);
    Array<int32_t> count({2}, stream);
    Tape tape;
    const AnyArray sums = [&] {
        const ScopedTape recording(tape);
        return utils::ArraySum(grid, stream, count, 1);
    }();
    count.Fill(4, stream);

    tape.Backward({{sums, OnesLike(sums, stream)}});

    EXPECT_EQ(
        ListFloats(*grid.GetGrad(), stream),
        (std::vector<float>{1, 1, 0, 0, 1, 1, 0, 0, 1, 1, 0, 0})
    );
}

TEST_F(UTILS_reduce, sums_integers_exactly)
{
    constexpr int32_t count = 2 * tile_size + 1;
    const std::vector<int64_t> wide(static_cast<size_t>(count), (int64_t{1} << 40) + 1);
    const std::vector<int32_t> narrow(static_cast<size_t>(count), -3);

    const AnyArray wide_sum = utils::ArraySum(Array<int64_t>(wide, GetStream()), GetStream());
    const Array<int32_t> narrow_values(narrow, GetStream());
    const AnyArray narrow_sum = utils::ArraySum(narrow_values, GetStream());
    const AnyArray inner = utils::ArrayInner(narrow_values, narrow_values, GetStream());

    EXPECT_EQ(Array<int64_t>(wide_sum).List(GetStream())[0], count * wide[0]);
    EXPECT_EQ(Array<int32_t>(narrow_sum).List(GetStream())[0], count * -3);
    EXPECT_EQ(Array<int32_t>(inner).List(GetStream())[0], count * 9);
}

TEST_F(UTILS_reduce, rejects_mismatched_outputs_and_bad_axes)
{
    const Stream stream = GetStream();
    const AnyArray grid = CountUpGrid(stream);
    const Array<float> sum = Zeros<float>({1}, stream);

    EXPECT_THROW(utils::ArraySum(Zeros<int32_t>({4}, stream), sum, stream), ArgumentError);
    EXPECT_THROW(utils::ArraySum(grid, sum, stream, std::nullopt, 0), ArgumentError);
    EXPECT_THROW(utils::ArraySum(grid, sum, stream, std::nullopt, 2), ArgumentError);
    EXPECT_THROW(utils::ArraySum(grid, sum, stream, 13), ArgumentError);
    EXPECT_THROW(utils::ArrayInner(grid, grid.Transpose(), sum, stream), ArgumentError);
}

TEST_F(UTILS_reduce, replays_a_captured_sum_like_an_eager_one)
{
    const Stream stream(GetDevice());
    const Array<float> values(CycleValues<float>(2 * tile_size + 1), stream);
    const Array<float> eager = Zeros<float>({1}, stream);
    const Array<float> replayed = Zeros<float>({1}, stream);
    utils::ArraySum(values, eager, stream);

    CaptureBegin(stream);
    utils::ArraySum(values, replayed, stream);
    const Graph graph = CaptureEnd(stream);
    CaptureLaunch(graph, stream);

    EXPECT_EQ(replayed.List(stream), eager.List(stream));
}

TEST_F(UTILS_reduce, sums_the_same_bits_on_every_run)
{
    const Stream stream = GetStream();
    std::vector<float> values;
    for (int32_t i = 0; i < 5 * tile_size; ++i)
        values.push_back(1.0f / static_cast<float>(i + 1));
    const Array<float> input(values, stream);
    const Array<float> first = Zeros<float>({1}, stream);
    const Array<float> second = Zeros<float>({1}, stream);

    utils::ArraySum(input, first, stream);
    utils::ArraySum(input, second, stream);

    const float first_sum = first.List(stream)[0];
    const float second_sum = second.List(stream)[0];
    EXPECT_EQ(std::memcmp(&first_sum, &second_sum, sizeof(float)), 0);
}

TEST_F(UTILS_reduce, passes_gradients_through_sums_and_inner_products)
{
    const Stream stream = GetStream();
    const std::vector<Vec2> pairs = {{1, 2}, {3, 4}, {5, 6}, {7, 8}, {9, 1}, {2, 3}};
    const AnyArray vectors = Array<Vec2>(pairs, stream);
    const AnyArray a = vectors.Reshape({2, 3}).WithGrad(stream);
    const AnyArray b = Clone(vectors.Reshape({3, 2}).Transpose(), stream).WithGrad(stream);
    const Array<int32_t> count({2}, stream);
    const auto reduce = [&](const std::vector<AnyArray>& inputs) {
        const AnyArray& first = inputs[0];
        const AnyArray& second = inputs[1];
        const AnyArray strided = second.Transpose();
        return std::vector<AnyArray>{
            utils::ArraySum(first, stream),
            utils::ArraySum(first, stream, 2, 1),
            utils::ArraySum(strided, stream, 4),
            utils::ArrayInner(first, second, stream, 4),
            utils::ArrayInner(first, second, stream, 1, 0),
            utils::ArrayInner(first, first, stream, std::nullopt, 1),
            utils::ArraySum(strided, stream, count),
            utils::ArrayInner(first, second, stream, count, 1),
        };
    };

    autodiff::GradCheck(reduce, {a, b}, stream);
}

TEST_F(UTILS_reduce, clears_the_gradient_of_a_strided_output_it_overwrites)
{
    const Stream stream = GetStream();
    const Array<double> values = Array<double>({1, 2, 3}, stream).WithGrad(stream);
    const Array<double> wide = Zeros<double>({4}, stream).WithGrad(stream);
    const AnyArray sum = AnyArray(wide)[{ArraySlice{1, 3, 2}}];
    Tape tape;
    {
        const ScopedTape recording(tape);
        utils::ArraySum(values, sum, stream);
    }

    tape.Backward({{wide, OnesLike(wide, stream)}});

    EXPECT_EQ(values.GetGrad()->List(stream), (std::vector<double>{1, 1, 1}));
    EXPECT_EQ(wide.GetGrad()->List(stream), (std::vector<double>{1, 0, 1, 1}));
}
