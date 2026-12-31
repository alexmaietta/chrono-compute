// SPDX-License-Identifier: BSD-3-Clause

#include <functional>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/array/tape/Tape.h"
#include "chrono_compute/runtime/device/Capture.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/module/Launch.h"
#include "chrono_compute/runtime/module/Module.h"
#include "chrono_compute/runtime/utils/Reduce.h"
#include "chrono_compute/spatial/mesh/Mesh.h"
#include "support/DeviceTest.h"
#include "utest_MODULE_variant_kernel_kernels.h"

using namespace chrono_compute;

namespace {

using MODULE_overwrites = DeviceTest;

constexpr const char* source = R"slang(
#include "chrono_compute/runtime/array/GradArrayView.h"

[Differentiable]
[shader("compute")]
[numthreads(64, 1, 1)]
void Square(uniform GradArrayView<float> values,
            uniform GradArrayView<float> squares,
            uint3 thread: SV_DispatchThreadID)
{
    int i = int(thread.x);
    if (i < Length(values))
        squares[i] = values[i] * values[i];
}

[Differentiable]
[shader("compute")]
[numthreads(1, 1, 1)]
void MultiplyRows(uniform GradArrayView<double, 3> values,
                  uniform GradArrayView<double, 2> products,
                  uint3 thread: SV_DispatchThreadID)
{
    int2 item = int2(thread.xy);
    int plane[1] = { item.x };
    no_diff GradArrayView<double, 2> rows = values.KeepTrailingAxes<1>(plane);
    products[item.x, item.y] = rows[0, item.y] * rows[1, item.y];
}
)slang";

Kernel GetKernel(const std::string& name)
{
    static const Module module(source);
    return module.GetKernel(name);
}

Array<float> Track(const std::vector<float>& values, const Stream& stream)
{
    return Array<float>(values, stream).WithGrad(stream);
}

void Square(const Array<float>& values, const Array<float>& squares, const Stream& stream)
{
    const uint32_t count = static_cast<uint32_t>(values.GetSize());
    Launch(GetKernel("Square"), {count, 1, 1}, {values, squares}, stream);
}

void Record(Tape& tape, const std::function<void()>& forward)
{
    const ScopedTape recording(tape);
    forward();
}

std::string CatchOverwrite(const Tape& tape, const AnyArray& output, const Stream& stream)
{
    try
    {
        tape.Backward({{output, OnesLike(output.Detach(), stream)}});
    }
    catch (const OverwriteError& error)
    {
        return error.what();
    }
    return "";
}

const TapeOptions checked = {true};

}  // namespace

TEST_F(MODULE_overwrites, names_the_first_element_changed_after_a_launch)
{
    const Stream stream = GetStream();
    const Array<float> values = Track({1.0f, 2.0f, 3.0f}, stream);
    const Array<float> squares = Track({0.0f, 0.0f, 0.0f}, stream);
    Tape tape(checked);
    Record(tape, [&] { Square(values, squares, stream); });

    EXPECT_EQ(CatchOverwrite(tape, squares, stream), "");
    values.Detach().Assign(std::vector<float>{1.0f, 5.0f, 6.0f}, stream);
    EXPECT_THAT(
        CatchOverwrite(tape, squares, stream), testing::HasSubstr("Element [1] of values of Square")
    );

    values.Detach().Assign(std::vector<float>{1.0f, 2.0f, 3.0f}, stream);
    EXPECT_EQ(CatchOverwrite(tape, squares, stream), "");
}

TEST_F(MODULE_overwrites, reports_a_value_its_own_kernel_replaced)
{
    const Stream stream = GetStream();
    const Array<float> values = Track({1.0f, 3.0f}, stream);
    Tape tape(checked);
    Record(tape, [&] { Square(values, values, stream); });

    EXPECT_THAT(CatchOverwrite(tape, values, stream), testing::HasSubstr("Element [1]"));
}

TEST_F(MODULE_overwrites, allows_reusing_an_array_that_was_only_written)
{
    const Stream stream = GetStream();
    const Array<float> values = Track({1.0f, 2.0f}, stream);
    const Array<float> squares = Track({0.0f, 0.0f}, stream);
    Tape tape(checked);
    Record(tape, [&] {
        Square(values, squares, stream);
        Square(values, squares, stream);
    });

    EXPECT_EQ(CatchOverwrite(tape, squares, stream), "");
}

TEST_F(MODULE_overwrites, leaves_the_gradients_of_strided_arrays_and_their_rows_unchanged)
{
    const Stream stream = GetStream();
    const AnyArray numbers =
        Array<double>(std::vector<double>{1, 2, 3, 4, 5, 6, 7, 8, 9, 10, 11, 12}, stream);
    const auto differentiate = [&](const TapeOptions& options) {
        const AnyArray values =
            numbers.Reshape({3, 2, 2}).WithGrad(stream).Transpose(std::vector<int32_t>{2, 1, 0});
        const AnyArray products = Zeros<double, 2>({2, 3}, stream).WithGrad(stream);
        Tape tape(options);
        Record(tape, [&] {
            Launch(GetKernel("MultiplyRows"), {2, 3, 1}, {values, products}, stream);
        });
        tape.Backward({{products, Ones<double, 2>({2, 3}, stream)}});
        return Array<double>(values.GetGrad()->Contiguous(stream).Flatten()).List(stream);
    };

    const std::vector<double> gradients = differentiate(checked);

    EXPECT_EQ(gradients, (std::vector<double>{3, 7, 11, 1, 5, 9, 4, 8, 12, 2, 6, 10}));
    EXPECT_EQ(gradients, differentiate({}));
}

TEST_F(MODULE_overwrites, finds_an_overwritten_element_of_a_row)
{
    const Stream stream = GetStream();
    const Array<double, 3> values = Ones<double, 3>({2, 2, 3}, stream).WithGrad(stream);
    const AnyArray products = Zeros<double, 2>({2, 3}, stream).WithGrad(stream);
    Tape tape(checked);
    Record(tape, [&] { Launch(GetKernel("MultiplyRows"), {2, 3, 1}, {values, products}, stream); });

    const AnyArray plain = values.Detach();
    plain[{1, 0, ArraySlice{2, 3}}].Zero(stream);

    EXPECT_THAT(
        CatchOverwrite(tape, products, stream),
        testing::HasSubstr("Element [1, 0, 2] of values of MultiplyRows")
    );
}

TEST_F(MODULE_overwrites, checks_header_kernels_and_the_arrays_inside_structures)
{
    const Stream stream = GetStream();
    const Array<Vec3> corners(
        std::vector<Vec3>{{0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}}, stream
    );
    const Mesh mesh(corners, Array<int32_t>(std::vector<int32_t>{0, 1, 2}, stream), stream);
    const Array<float> weights({1.0f, 1.0f, 1.0f}, stream);
    const Array<float> values = Track({1.0f, 2.0f, 3.0f}, stream);
    const Array<float> total = Track({0.0f}, stream);
    const Array<float> distance = Track({0.0f}, stream);
    Tape sums(checked);
    Tape distances(checked);
    Record(sums, [&] {
        Launch(module_test::AddScaledSquares, {3, 1, 1}, {values, weights, 1.0f, total}, stream);
    });
    Record(distances, [&] {
        Launch(module_test::MeasureDistance, {1, 1, 1}, {mesh, Vec3{3, 0, 0}, distance}, stream);
    });
    EXPECT_EQ(CatchOverwrite(sums, total, stream), "");
    EXPECT_EQ(CatchOverwrite(distances, distance, stream), "");

    values.Detach().Zero(stream);
    corners.Detach().Zero(stream);

    EXPECT_THAT(CatchOverwrite(sums, total, stream), testing::HasSubstr("Element [0] of"));
    EXPECT_THAT(
        CatchOverwrite(distances, distance, stream), testing::HasSubstr("Element [1] of an array")
    );
}

TEST_F(MODULE_overwrites, checks_the_factors_of_inner_products)
{
    const Stream stream = GetStream();
    const Array<float> values = Track({1.0f, 2.0f}, stream);
    const Array<float> factors({3.0f, 4.0f}, stream);
    const Array<float> product = Track({0.0f}, stream);
    Tape tape(checked);
    Record(tape, [&] { utils::ArrayInner(values, factors, product, stream); });
    EXPECT_EQ(CatchOverwrite(tape, product, stream), "");

    factors.Detach().Zero(stream);

    EXPECT_THAT(CatchOverwrite(tape, product, stream), testing::HasSubstr("ArrayInner"));
}

TEST_F(MODULE_overwrites, cannot_be_checked_in_a_capture)
{
    const Stream stream = GetStream();
    const Array<float> values = Track({1.0f, 2.0f}, stream);
    const Array<float> squares = Track({0.0f, 0.0f}, stream);
    const Array<float> seed = Ones<float>({2}, stream);
    Tape tape(checked);
    Record(tape, [&] { Square(values, squares, stream); });

    const ScopedCapture capture(stream);

    EXPECT_THROW(tape.Backward({{squares, seed}}), ArgumentError);
}

TEST_F(MODULE_overwrites, checks_inputs_that_have_no_gradient)
{
    const Stream stream = GetStream();
    Array<float> values({1.0f, 2.0f}, stream);
    const Array<float> squares = Track({0.0f, 0.0f}, stream);
    Tape tape(checked);
    Record(tape, [&] { Square(values, squares, stream); });
    EXPECT_EQ(CatchOverwrite(tape, squares, stream), "");

    values.Assign(std::vector<float>{1.0f, 5.0f}, stream);

    EXPECT_THAT(CatchOverwrite(tape, squares, stream), testing::HasSubstr("Element [1]"));
}
