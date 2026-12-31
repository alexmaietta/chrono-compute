// SPDX-License-Identifier: BSD-3-Clause

#include <array>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Capture.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/module/Launch.h"
#include "chrono_compute/runtime/module/Module.h"
#include "support/DeviceTest.h"

using namespace chrono_compute;

namespace {

using MODULE_backward = DeviceTest;

constexpr const char* source = R"slang(
#include "chrono_compute/runtime/array/GradArrayView.h"

struct Spring
{
    float stiffness;
    float damping;
};

[Differentiable]
[shader("compute")]
[CudaMaxRegisters(64)]
[numthreads(64, 1, 1)]
void Stretch(uniform GradArrayView<Vec3> points,
             uniform ArrayView<int> picks,
             uniform Spring spring,
             uniform GradArrayView<float> energies,
             uniform GradArrayView<float> total,
             uniform ArrayView<int> launches,
             uint3 thread: SV_DispatchThreadID)
{
    int i = int(thread.x);
    if (i >= Length(energies))
        return;

    AtomicAdd(launches, 0, 1);
    energies[i] = spring.stiffness * dot(points[picks[i]], points[picks[i]]);
    AtomicAdd(total, 0, energies[i]);
}

[Differentiable]
[shader("compute")]
[numthreads(64, 1, 1)]
void Double(uniform GradArrayView<float> values, uint3 thread: SV_DispatchThreadID)
{
    int i = int(thread.x);
    if (i < Length(values))
        values[i] = 2.0f * values[i];
}

[Differentiable]
[shader("compute")]
[numthreads(64, 1, 1)]
void Square<T : __BuiltinFloatingPointType>(uniform GradArrayView<T, 2> values,
                                            uniform GradArrayView<T, 2> squares,
                                            uint3 thread: SV_DispatchThreadID)
    where T : IGradientElement
{
    int2 i = int2(thread.xy);
    if (all(i < int2(values.shape[0], values.shape[1])))
        squares[i.x, i.y] = values[i.x, i.y] * values[i.x, i.y];
}

[Differentiable]
[shader("compute")]
[numthreads(1, 1, 1)]
void Deduct(uniform GradArrayView<Vec3> offsets, uniform GradArrayView<Vec3, 2> totals)
{
    AtomicSub(totals, 0, 1, 2.0f * offsets[0]);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void Plain(uniform ArrayView<float> values)
{
    values[0] = 0.0f;
}
)slang";

const Module& GetModule()
{
    static const Module module(source);
    return module;
}

struct Spring {
    float stiffness;
    float damping;
};

const DataType spring_dtype =
    DefineStruct("Spring", {{"stiffness", dtype_for<float>}, {"damping", dtype_for<float>}});

std::string CatchArgumentError(const std::function<void()>& call)
{
    try
    {
        call();
    }
    catch (const ArgumentError& error)
    {
        return error.what();
    }
    return "";
}

void ExpectEqual(const std::vector<Vec3>& actual, const std::vector<Vec3>& expected)
{
    ASSERT_EQ(actual.size(), expected.size());
    for (size_t index = 0; index < actual.size(); ++index)
    {
        EXPECT_FLOAT_EQ(actual[index].x, expected[index].x) << "row " << index;
        EXPECT_FLOAT_EQ(actual[index].y, expected[index].y) << "row " << index;
        EXPECT_FLOAT_EQ(actual[index].z, expected[index].z) << "row " << index;
    }
}

struct StretchedSprings {
    explicit StretchedSprings(const Stream& stream)
        : points(Array<Vec3>({{1.0f, 2.0f, 0.0f}, {0.0f, 0.0f, 3.0f}}, stream).WithGrad(stream)),
          picks({0, 1, 0}, stream),
          energies(Zeros<float>({3}, stream).WithGrad(stream)),
          total(Zeros<float>({1}, stream).WithGrad(Ones<float>({1}, stream))),
          launches(Zeros<int32_t>({1}, stream))
    {
    }

    void Run(const Kernel& kernel, const Stream& stream) const
    {
        const Spring spring = {2.0f, 0.0f};
        const KernelArgument spring_argument(
            {ParameterKind::Value, spring_dtype}, &spring, sizeof(spring)
        );
        Launch(
            kernel, {3, 1, 1}, {points, picks, spring_argument, energies, total, launches}, stream
        );
    }

    Array<Vec3> points;
    Array<int32_t> picks;
    Array<float> energies;
    Array<float> total;
    Array<int32_t> launches;
};

const std::vector<Vec3> stretch_gradient = {{8.0f, 16.0f, 0.0f}, {0.0f, 0.0f, 12.0f}};

}  // namespace

TEST_F(MODULE_backward, sums_the_slopes_of_every_thread_that_read_an_element)
{
    const StretchedSprings springs(GetStream());
    const Kernel stretch = GetModule().GetKernel("Stretch");

    springs.Run(stretch, GetStream());
    springs.Run(stretch.GetBackward(), GetStream());

    ExpectEqual(springs.points.GetGrad()->List(GetStream()), stretch_gradient);
}

TEST_F(MODULE_backward, leaves_the_results_of_the_forward_kernel_alone)
{
    const StretchedSprings springs(GetStream());
    const Kernel stretch = GetModule().GetKernel("Stretch");

    springs.Run(stretch, GetStream());
    springs.Run(stretch.GetBackward(), GetStream());

    EXPECT_EQ(springs.energies.List(GetStream()), (std::vector<float>{10.0f, 18.0f, 10.0f}));
    EXPECT_EQ(springs.total.List(GetStream()), std::vector<float>{38.0f});
    EXPECT_EQ(springs.launches.List(GetStream()), std::vector<int32_t>{3});
}

TEST_F(MODULE_backward, clears_the_gradient_of_what_it_wrote_and_keeps_that_of_what_it_added_to)
{
    const StretchedSprings springs(GetStream());
    const Kernel stretch = GetModule().GetKernel("Stretch");
    springs.energies.GetGrad()->Fill(5.0f, GetStream());

    springs.Run(stretch, GetStream());
    springs.Run(stretch.GetBackward(), GetStream());

    EXPECT_EQ(
        springs.energies.GetGrad()->List(GetStream()), (std::vector<float>{0.0f, 0.0f, 0.0f})
    );
    EXPECT_EQ(springs.total.GetGrad()->List(GetStream()), std::vector<float>{1.0f});
}

TEST_F(MODULE_backward, replays_from_a_graph_as_it_runs_eagerly)
{
    const StretchedSprings springs(GetStream());
    const Kernel stretch = GetModule().GetKernel("Stretch");

    ScopedCapture capture(GetStream());
    springs.Run(stretch, GetStream());
    springs.Run(stretch.GetBackward(), GetStream());
    CaptureLaunch(capture.End(), GetStream());

    ExpectEqual(springs.points.GetGrad()->List(GetStream()), stretch_gradient);
}

TEST_F(MODULE_backward, differentiates_an_update_in_place)
{
    const Array<float> values =
        Array<float>({1.0f, 2.0f}, GetStream()).WithGrad(Array<float>({3.0f, 5.0f}, GetStream()));

    Launch(GetModule().GetKernel("Double").GetBackward(), {2, 1, 1}, {values}, GetStream());

    EXPECT_EQ(values.GetGrad()->List(GetStream()), (std::vector<float>{6.0f, 10.0f}));
    EXPECT_EQ(values.List(GetStream()), (std::vector<float>{1.0f, 2.0f}));
}

TEST_F(MODULE_backward, differentiates_atomic_subtraction)
{
    const Array<Vec3> offsets =
        Array<Vec3>({{1.0f, 2.0f, 3.0f}}, GetStream()).WithGrad(GetStream());
    const Array<Vec3, 2> totals =
        Zeros<Vec3, 2>({1, 2}, GetStream()).WithGrad(Ones<Vec3, 2>({1, 2}, GetStream()));
    const Kernel deduct = GetModule().GetKernel("Deduct");

    Launch(deduct, {1, 1, 1}, {offsets, totals}, GetStream());
    Launch(deduct.GetBackward(), {1, 1, 1}, {offsets, totals}, GetStream());

    ExpectEqual(totals.List(GetStream()), {{0.0f, 0.0f, 0.0f}, {-2.0f, -4.0f, -6.0f}});
    ExpectEqual(offsets.GetGrad()->List(GetStream()), {{-2.0f, -2.0f, -2.0f}});
}

TEST_F(MODULE_backward, differentiates_debug_modules)
{
    const KernelMode previous = GetKernelMode();
    SetKernelMode(KernelMode::Debug);
    const Kernel backward = Module(source).GetKernel("Double").GetBackward();
    SetKernelMode(previous);
    const Array<float> values =
        Array<float>({1.0f, 2.0f}, GetStream()).WithGrad(Ones<float>({2}, GetStream()));

    Launch(backward, {2, 1, 1}, {values}, GetStream());

    EXPECT_EQ(values.GetGrad()->List(GetStream()), (std::vector<float>{2.0f, 2.0f}));
}

TEST_F(MODULE_backward, runs_without_gradients)
{
    const Array<float> values({1.0f, 2.0f}, GetStream());
    const Kernel twice = GetModule().GetKernel("Double");

    Launch(twice, {2, 1, 1}, {values}, GetStream());
    Launch(twice.GetBackward(), {2, 1, 1}, {values}, GetStream());

    EXPECT_EQ(values.List(GetStream()), (std::vector<float>{2.0f, 4.0f}));
}

TEST_F(MODULE_backward, differentiates_specialized_kernels_and_transposed_arrays)
{
    const std::array<int32_t, 2> shape = {2, 2};
    const Array<float, 2> rows =
        Array<float, 2>(
            static_cast<const AnyArray&>(Array<float>({1.0f, 2.0f, 3.0f, 4.0f}, GetStream()))
                .Reshape({2, 2})
        )
            .WithGrad(GetStream());
    const Array<float, 2> columns(static_cast<const AnyArray&>(rows).Transpose());
    const Array<float, 2> seeds(
        static_cast<const AnyArray&>(Array<float>({1.0f, 0.0f, 10.0f, 0.0f}, GetStream()))
            .Reshape({2, 2})
    );
    const Array<float, 2> squares = Zeros<float, 2>(shape, GetStream()).WithGrad(seeds);
    const Kernel square = GetModule().GetKernel("Square").Specialize({"float"});

    Launch(square.GetBackward(), {2, 2, 1}, {columns, squares}, GetStream());

    EXPECT_TRUE(square.IsDifferentiable());
    EXPECT_EQ(rows.GetGrad()->List(GetStream()), (std::vector<float>{2.0f, 40.0f, 0.0f, 0.0f}));
}

TEST_F(MODULE_backward, builds_the_backward_kernel_once_with_the_parameters_of_the_forward_one)
{
    const Kernel stretch = GetModule().GetKernel("Stretch");
    const Kernel backward = stretch.GetBackward();

    EXPECT_EQ(&backward.GetCode(), &stretch.GetBackward().GetCode());
    EXPECT_EQ(backward.GetName(), "StretchBackward");
    EXPECT_EQ(backward.GetCode().max_registers, 64);
    ASSERT_EQ(backward.GetParameters().size(), stretch.GetParameters().size());
    for (size_t index = 0; index < backward.GetParameters().size(); ++index)
    {
        EXPECT_EQ(backward.GetParameters()[index].type, stretch.GetParameters()[index].type);
        EXPECT_EQ(backward.GetParameters()[index].offset, stretch.GetParameters()[index].offset);
    }
}

TEST_F(MODULE_backward, explains_why_a_kernel_has_no_backward_kernel)
{
    const Kernel plain = GetModule().GetKernel("Plain");

    EXPECT_FALSE(plain.IsDifferentiable());
    EXPECT_EQ(
        CatchArgumentError([&] { plain.GetBackward(); }),
        "Plain has no backward kernel, mark it [Differentiable] to get one"
    );
    EXPECT_EQ(
        CatchArgumentError([&] { GetModule().GetKernel("Square").GetBackward(); }),
        "Square is generic, specialize it before differentiating it"
    );
}
