// SPDX-License-Identifier: BSD-3-Clause

#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/autodiff/GradCheck.h"
#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/array/tape/Tape.h"
#include "chrono_compute/runtime/module/Launch.h"
#include "chrono_compute/runtime/module/Module.h"
#include "support/DeviceTest.h"

using namespace chrono_compute;

namespace {

using AUTODIFF_grad_check = DeviceTest;

constexpr const char* source = R"slang(
#include "chrono_compute/runtime/array/GradArrayView.h"

#define WEIGH_POINTS(Name, Scalar) \
    [Differentiable] \
    [shader("compute")] \
    [numthreads(64, 1, 1)] \
    void Name(uniform GradArrayView<vector<Scalar, 3>> points, \
              uniform ArrayView<int> picks, \
              uniform GradArrayView<Scalar> weights, \
              uint3 thread: SV_DispatchThreadID) \
    { \
        int i = int(thread.x); \
        if (i < Length(weights)) \
            weights[i] = points[picks[i]].x * points[picks[i]].x * points[picks[i]].y; \
    }

WEIGH_POINTS(WeighFloats, float)
WEIGH_POINTS(WeighDoubles, double)

[BackwardDerivative(DoubleWronglyBackward)]
float DoubleWrongly(float value)
{
    return 2.0f * value;
}

void DoubleWronglyBackward(inout DifferentialPair<float> value, float slope)
{
    value = diffPair(value.p, 3.0f * slope);
}

[Differentiable]
[shader("compute")]
[numthreads(64, 1, 1)]
void Double(uniform GradArrayView<float> values,
            uniform GradArrayView<float> doubles,
            uint3 thread: SV_DispatchThreadID)
{
    int i = int(thread.x);
    if (i < Length(values))
        doubles[i] = i == 1 ? DoubleWrongly(values[i]) : 2.0f * values[i];
}
)slang";

const Module& GetModule()
{
    static const Module module(source);
    return module;
}

template <typename T>
void CheckWeights(const std::string& kernel, const Stream& stream)
{
    using Point = Vector<T, 3>;
    const Array<Point> points = Array<Point>({{T(0.5), T(2), T(1)}, {T(-1), T(3), T(4)}}, stream);
    const Array<int32_t> picks({1, 0, 1}, stream);
    const auto weigh = [&](const std::vector<AnyArray>& inputs) {
        const AnyArray weights = Zeros({3}, dtype_for<T>, stream).WithGrad(stream);
        Launch(GetModule().GetKernel(kernel), {3, 1, 1}, {inputs[0], inputs[1], weights}, stream);
        return std::vector<AnyArray>{weights};
    };

    EXPECT_NO_THROW(autodiff::GradCheck(weigh, {points.WithGrad(stream), picks}, stream));
    EXPECT_EQ(points.List(stream)[0].x, T(0.5));
}

}  // namespace

TEST_F(AUTODIFF_grad_check, accepts_right_gradients_and_leaves_the_inputs_alone)
{
    CheckWeights<float>("WeighFloats", GetStream());
    CheckWeights<double>("WeighDoubles", GetStream());
}

TEST_F(AUTODIFF_grad_check, names_the_first_wrong_derivative)
{
    const Array<float> values = Array<float>({1.0f, 2.0f, 3.0f}, GetStream()).WithGrad(GetStream());
    const auto twice = [&](const std::vector<AnyArray>& inputs) {
        const AnyArray doubles = ZerosLike(inputs[0], GetStream()).WithGrad(GetStream());
        Launch(GetModule().GetKernel("Double"), {3, 1, 1}, {inputs[0], doubles}, GetStream());
        return std::vector<AnyArray>{inputs[0], doubles};
    };

    try
    {
        autodiff::GradCheck(twice, {values}, GetStream());
        FAIL() << "The wrong derivative passed";
    }
    catch (const autodiff::GradientError& error)
    {
        const std::string message = error.what();
        EXPECT_NE(message.find("1 of 18 derivatives differ"), std::string::npos) << message;
        EXPECT_NE(message.find("scalar 1 of output 1 by scalar 1 of input 0"), std::string::npos)
            << message;
    }
}

TEST_F(AUTODIFF_grad_check, needs_gradients_on_both_ends)
{
    const Array<float> plain({1.0f}, GetStream());
    const auto pass_on = [](const std::vector<AnyArray>& inputs) { return inputs; };
    const auto detach = [](const std::vector<AnyArray>& inputs) {
        return std::vector<AnyArray>{inputs[0].Detach()};
    };

    EXPECT_THROW(autodiff::GradCheck(detach, {}, GetStream()), ArgumentError);
    EXPECT_THROW(autodiff::GradCheck(pass_on, {plain}, GetStream()), ArgumentError);
    EXPECT_THROW(
        autodiff::GradCheck(detach, {plain.WithGrad(GetStream())}, GetStream()), ArgumentError
    );
}

TEST_F(AUTODIFF_grad_check, names_the_wrong_launch_of_a_tape)
{
    const AnyArray points =
        Array<Vec3>({{0.5f, 2.0f, 1.0f}, {-1.0f, 3.0f, 4.0f}}, GetStream()).WithGrad(GetStream());
    const Array<int32_t> picks({1, 0, 1}, GetStream());
    const AnyArray weights = Zeros<float>({3}, GetStream()).WithGrad(GetStream());

    Tape tape;
    {
        const ScopedTape recording(tape);
        Launch(
            GetModule().GetKernel("WeighFloats"), {3, 1, 1}, {points, picks, weights}, GetStream()
        );
    }
    EXPECT_NO_THROW(autodiff::GradCheckTape(tape));

    const AnyArray doubles = Zeros<float>({3}, GetStream()).WithGrad(GetStream());
    {
        const ScopedTape recording(tape);
        Launch(GetModule().GetKernel("Double"), {3, 1, 1}, {weights, doubles}, GetStream());
    }
    try
    {
        autodiff::GradCheckTape(tape);
        FAIL() << "The wrong launch passed";
    }
    catch (const autodiff::GradientError& error)
    {
        const std::string message = error.what();
        EXPECT_NE(message.find("Double has wrong gradients"), std::string::npos) << message;
    }
}
