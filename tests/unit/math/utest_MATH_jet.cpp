// SPDX-License-Identifier: BSD-3-Clause

#include <algorithm>
#include <array>
#include <cmath>
#include <cstddef>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "support/DeviceTest.h"
#include "utest_MATH_math_kernels.h"

using namespace chrono_compute;

namespace {

using MATH_jet = DeviceTest;
using Point = std::array<double, 6>;

double EvaluateEnergy(const Point& x)
{
    const Vec3d a = {x[0], x[1], x[2]};
    const Vec3d b = {x[3], x[4], x[5]};
    const double stretch = Length(b - a) - 0.7;
    const double area = Length(Cross(a, b));

    const double lengths = stretch * stretch * stretch + std::pow(area, 1.5) + std::log(area + 1.0);
    const double curves =
        std::sin(x[0] * x[4]) + std::exp(0.3 * x[1]) / (2.0 + x[2] * x[2]) + std::atan2(x[3], x[5]);
    const double angles =
        std::cos(x[1]) * std::tan(0.4 * x[2]) - std::asin(0.5 * x[4]) * std::acos(0.3 * x[0]);
    const double kinks = std::abs(x[5]) * x[1] + std::max(x[0], x[1]) * std::min(x[3], x[4]);
    return lengths + curves + angles + kinks;
}

double EvaluateMoved(Point x, size_t first, double first_step, size_t second, double second_step)
{
    x[first] += first_step;
    x[second] += second_step;
    return EvaluateEnergy(x);
}

double EstimateSlope(const Point& x, size_t axis)
{
    constexpr double step = 1e-5;
    const double after = EvaluateMoved(x, axis, step, axis, 0.0);
    const double before = EvaluateMoved(x, axis, -step, axis, 0.0);
    return (after - before) / (2.0 * step);
}

double EstimateCurvature(const Point& x, size_t row, size_t column)
{
    constexpr double step = 1e-4;
    const double along =
        EvaluateMoved(x, row, step, column, step) + EvaluateMoved(x, row, -step, column, -step);
    const double across =
        EvaluateMoved(x, row, step, column, -step) + EvaluateMoved(x, row, -step, column, step);
    return (along - across) / (4.0 * step * step);
}

}  // namespace

TEST_F(MATH_jet, carry_gradients_and_hessians_through_an_energy)
{
    constexpr double tolerance = 2e-5;
    const Point point = {0.4, -0.3, 0.2, 1.3, 0.6, -0.5};
    SpatialVector start = {};
    std::transform(point.begin(), point.end(), start.components, [](double value) {
        return static_cast<float>(value);
    });

    const Array<float> values = Zeros<float>({2}, GetStream());
    const Array<SpatialVector> gradients = Zeros<SpatialVector>({2}, GetStream());
    const Array<SpatialMatrix> hessians = Zeros<SpatialMatrix>({1}, GetStream());
    Launch(
        math_test::EvaluateJets,
        {1, 1, 1},
        {Array<SpatialVector>({start}, GetStream()), values, gradients, hessians},
        GetStream()
    );
    const std::vector<float> found_values = values.List(GetStream());
    const std::vector<SpatialVector> found_gradients = gradients.List(GetStream());
    const SpatialMatrix hessian = hessians.List(GetStream())[0];

    for (size_t order = 0; order < 2; ++order)
    {
        EXPECT_NEAR(found_values[order], EvaluateEnergy(point), tolerance);
        for (size_t axis = 0; axis < point.size(); ++axis)
            EXPECT_NEAR(
                found_gradients[order].components[axis], EstimateSlope(point, axis), tolerance
            ) << "order "
              << order << " axis " << axis;
    }
    for (size_t row = 0; row < point.size(); ++row)
        for (size_t column = 0; column < point.size(); ++column)
            EXPECT_NEAR(
                hessian.rows[row].components[column],
                EstimateCurvature(point, row, column),
                tolerance
            ) << "row "
              << row << " column " << column;
}
