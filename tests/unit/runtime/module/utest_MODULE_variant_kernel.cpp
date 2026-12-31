// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/module/VariantKernel.h"

#include <cmath>
#include <cstdint>
#include <optional>
#include <random>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/autodiff/GradCheck.h"
#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/array/tape/Tape.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Capture.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/spatial/mesh/Mesh.h"
#include "support/DeviceTest.h"
#include "utest_MODULE_variant_kernel_kernels.h"

using namespace chrono_compute;

namespace {

using MODULE_variant_kernel = DeviceTest;

class MODULE_variant_kernel_in_order : public DeviceTest {
  private:
    ScopedDeviceConfig m_config = {GetDevice(), {Determinism::RunToRun}};
};

constexpr int32_t drawn_count = 20000;

template <typename T>
std::vector<T> DrawValues()
{
    std::mt19937 generator(5);
    std::uniform_real_distribution<T> distribution(T(-1), T(1));

    std::vector<T> values;
    for (int32_t item = 0; item < drawn_count; ++item)
        values.push_back(distribution(generator));
    return values;
}

Array<float> Track(const std::vector<float>& values, const Stream& stream)
{
    return Array<float>(values, stream).WithGrad(stream);
}

std::vector<float> ListGrad(const Array<float>& array, const Stream& stream)
{
    return Array<float>(*array.GetGrad()).List(stream);
}

void AddSquares(const Array<float>& values, const Array<float>& total, const Stream& stream)
{
    const Array<float> weights({1.0f, 2.0f, 3.0f}, stream);
    Launch(module_test::AddScaledSquares, {3, 1, 1}, {values, weights, 0.5f, total}, stream);
}

struct WeighedSum {
    Array<float> gain;
    Array<float> total;

    std::vector<float> List(const Stream& stream) const
    {
        return {total.List(stream).front(), ListGrad(gain, stream).front()};
    }
};

WeighedSum WeighDrawnValues(const Stream& stream)
{
    const WeighedSum sum = {Track({0.7f}, stream), Track({0.0f}, stream)};
    Tape tape;
    {
        const ScopedTape recording(tape);
        Launch(
            module_test::Weigh,
            {drawn_count, 1, 1},
            {Track(DrawValues<float>(), stream), sum.gain, sum.total},
            stream
        );
    }
    tape.Backward(sum.total);
    return sum;
}

Mesh BuildTriangle(const Array<Vec3>& points, const Stream& stream)
{
    return Mesh(points, Array<int32_t>(std::vector<int32_t>{0, 1, 2}, stream), stream);
}

Array<Vec3> TrackCorners(const Stream& stream)
{
    const std::vector<Vec3> corners = {{0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}};
    return Array<Vec3>(corners, stream).WithGrad(stream);
}

}  // namespace

TEST_F(MODULE_variant_kernel, matches_finite_differences)
{
    const auto run = [](const std::vector<AnyArray>& inputs) {
        const Array<float> total = Track({0.0f}, GetStream());
        AddSquares(Array<float>(inputs[0]), total, GetStream());
        return std::vector<AnyArray>{total};
    };

    autodiff::GradCheck(run, {Track({1.0f, -2.0f, 0.5f}, GetStream())}, GetStream());
}

TEST_F(MODULE_variant_kernel, refuses_gradients_it_cannot_carry)
{
    const Stream stream = GetStream();
    const Array<double> values = Array<double>({1.0, -2.0, 3.0}, stream).WithGrad(stream);
    const Array<double> sum = Zeros<double>({1}, stream);
    const Array<int32_t> kept = Empty<int32_t>({3}, GetDevice()).WithCount(stream);
    const auto keep_positive = [&](const Array<double>& read) {
        Launch(module_test::KeepPositive, {3, 1, 1}, {read, kept, sum}, stream);
    };

    EXPECT_NO_THROW(keep_positive(values));
    Tape tape;
    const ScopedTape recording(tape);
    EXPECT_THROW(keep_positive(values), ArgumentError);
    EXPECT_NO_THROW(keep_positive(values.Detach()));
}

TEST_F(MODULE_variant_kernel, can_be_checked_on_a_tape)
{
    const Array<float> total = Track({0.0f}, GetStream());
    Tape tape;
    {
        const ScopedTape recording(tape);
        AddSquares(Track({1.0f, -2.0f, 0.5f}, GetStream()), total, GetStream());
    }

    EXPECT_NO_THROW(autodiff::GradCheckTape(tape));
    EXPECT_THROW(autodiff::GradCheckTape(tape, {std::nullopt, 0.0, 0.0}), autodiff::GradientError);
}

TEST_F(MODULE_variant_kernel, keeps_every_argument_alive_until_the_backward_pass)
{
    const Array<Vec3> corners = TrackCorners(GetStream());
    const Array<float> distance = Track({0.0f}, GetStream());
    Tape tape;
    {
        const ScopedTape recording(tape);
        const Mesh mesh = BuildTriangle(corners, GetStream());
        const Vec3 beyond_second_corner = {3.0f, 0.0f, 0.0f};
        Launch(
            module_test::MeasureDistance,
            {1, 1, 1},
            {mesh, beyond_second_corner, distance},
            GetStream()
        );
    }

    tape.Backward(distance);

    EXPECT_EQ(distance.List(GetStream()), std::vector<float>{2.0f});
    EXPECT_EQ(Array<Vec3>(*corners.GetGrad()).List(GetStream())[1].x, -1.0f);
}

TEST_F(MODULE_variant_kernel, holds_structures_given_as_typed_pointers)
{
    const Array<Vec3> corners = TrackCorners(GetStream());
    const Array<float> distance = Track({0.0f}, GetStream());
    Tape tape;
    {
        const ScopedTape recording(tape);
        const Mesh mesh = BuildTriangle(corners, GetStream());
        const Vec3 beyond_second_corner = {3.0f, 0.0f, 0.0f};
        Launch(
            module_test::MeasureDistanceToMesh,
            1,
            {mesh, beyond_second_corner, distance},
            GetStream()
        );
    }

    tape.Backward(distance);

    EXPECT_EQ(Array<Vec3>(*corners.GetGrad()).List(GetStream())[1].x, -1.0f);
}

TEST_F(MODULE_variant_kernel, keeps_the_memory_of_dropped_arrays_until_the_backward_pass)
{
    const Stream stream = GetStream();
    const Array<float> values = Track({1.0f, -2.0f, 3.0f}, stream);
    const Array<float> total = Track({0.0f}, stream);
    Tape tape;
    {
        const ScopedTape recording(tape);
        AddSquares(values, total, stream);
    }
    stream.Synchronize();

    const Array<float> reused(std::vector<float>{100.0f, 100.0f, 100.0f}, stream);
    tape.Backward(total);

    EXPECT_EQ(ListGrad(values, stream), (std::vector<float>{1.0f, -4.0f, 9.0f}));
}

TEST_F(MODULE_variant_kernel, replays_a_captured_step_as_it_runs_eagerly)
{
    const Array<float> values = Track({1.0f, -2.0f, 3.0f}, GetStream());
    const Array<float> total = Track({0.0f}, GetStream());

    ScopedCapture capture(GetStream());
    Tape tape;
    {
        const ScopedTape recording(tape);
        AddSquares(values, total, GetStream());
    }
    tape.Backward(total);
    CaptureLaunch(capture.End(), GetStream());

    EXPECT_EQ(total.List(GetStream()), std::vector<float>{18.0f});
    EXPECT_EQ(ListGrad(values, GetStream()), (std::vector<float>{1.0f, -4.0f, 9.0f}));
}

TEST_F(MODULE_variant_kernel, follows_the_arrays_and_structures_a_struct_holds)
{
    const Stream stream = GetStream();
    const Array<Vec3> corners = TrackCorners(stream);
    std::optional<Mesh> mesh = BuildTriangle(corners, stream);
    const AnyArray points =
        Array<Vec3>({{0.2f, 0.2f, 2.0f}, {0.2f, 0.2f, 3.0f}}, stream).WithGrad(stream);
    const Array<float> distances = Track({0.0f, 0.0f}, stream);
    const AnyArray point_grads = *points.GetGrad();
    Tape tape;
    {
        const ScopedTape recording(tape);
        Launch(
            module_test::MeasureSurvey, {2, 1, 1}, {{Array<Vec3>(points), distances, *mesh}}, stream
        );
    }

    tape.Backward({{distances, Ones<float, 1>({2}, stream)}});
    const std::vector<Vec3> slopes = Array<Vec3>(point_grads).List(stream);
    EXPECT_NEAR(slopes[0].z, 1.0f, 1e-5f);
    EXPECT_NEAR(slopes[1].z, 1.0f, 1e-5f);
    const std::vector<Vec3> corner_slopes = Array<Vec3>(*corners.GetGrad()).List(stream);
    EXPECT_NEAR(corner_slopes[0].z + corner_slopes[1].z + corner_slopes[2].z, -2.0f, 1e-5f);

    tape.Zero();
    EXPECT_EQ(Array<Vec3>(point_grads).List(stream)[0].z, 0.0f);
    EXPECT_EQ(Array<Vec3>(*corners.GetGrad()).List(stream)[0].z, 0.0f);

    mesh->Refit(stream);
    EXPECT_THROW(tape.Backward({{distances, Ones<float, 1>({2}, stream)}}), OverwriteError);
}

TEST_F(MODULE_variant_kernel, notices_overwritten_arrays_a_struct_holds)
{
    const Stream stream = GetStream();
    const Mesh mesh = BuildTriangle(TrackCorners(stream), stream);
    const AnyArray points = Array<Vec3>({{0.2f, 0.2f, 2.0f}}, stream).WithGrad(stream);
    const Array<float> distances = Track({0.0f}, stream);
    Tape tape({true});
    {
        const ScopedTape recording(tape);
        Launch(
            module_test::MeasureSurvey, {1, 1, 1}, {{Array<Vec3>(points), distances, mesh}}, stream
        );
    }

    EXPECT_NO_THROW(tape.Backward({{distances, Ones<float, 1>({1}, stream)}}));

    Copy(points, Array<Vec3>({{0.2f, 0.2f, 5.0f}}, stream), stream);
    EXPECT_THROW(tape.Backward({{distances, Ones<float, 1>({1}, stream)}}), OverwriteError);
}

TEST_F(MODULE_variant_kernel, refuses_lost_gradients_and_changed_structures)
{
    const Stream stream = GetStream();
    const Array<float> tracked = Track({1.0f, 2.0f, 3.0f}, stream);
    const Array<float> distance = Track({0.0f}, stream);
    Mesh mesh = BuildTriangle(TrackCorners(stream), stream);
    Tape tape;
    {
        const ScopedTape recording(tape);
        EXPECT_THROW(
            Launch(
                module_test::AddScaledSquares, {3, 1, 1}, {tracked, tracked, 1.0f, distance}, stream
            ),
            ArgumentError
        );
        Launch(module_test::MeasureDistance, {1, 1, 1}, {mesh, Vec3{}, distance}, stream);
    }

    mesh.Refit(stream);

    EXPECT_THROW(tape.Backward(distance), OverwriteError);
}

TEST_F(MODULE_variant_kernel, differentiates_each_specialization_of_a_generic_kernel)
{
    const Stream stream = GetStream();
    const std::vector<std::vector<std::string>> choices = {
        {"Parabola", "Wave"}, {"Wave", "Parabola"}
    };
    std::vector<std::vector<float>> grads;
    for (const std::vector<std::string>& curves : choices)
    {
        const Array<float> values = Track({0.5f, -2.0f}, stream);
        const Array<float> total = Track({0.0f}, stream);
        Tape tape({true});
        {
            const ScopedTape recording(tape);
            const auto add_bent = Specialize(module_test::AddBent, curves);
            Launch(add_bent, {2, 1, 1}, {values, total}, stream);
        }
        tape.Backward(total);
        grads.push_back(ListGrad(values, stream));
    }

    constexpr float tolerance = 1e-5f;
    EXPECT_NEAR(grads[0][0], 2.0f * 0.5f * std::cos(0.25f), tolerance);
    EXPECT_NEAR(grads[0][1], 2.0f * -2.0f * std::cos(4.0f), tolerance);
    EXPECT_NEAR(grads[1][0], std::sin(2.0f * 0.5f), tolerance);
    EXPECT_NEAR(grads[1][1], std::sin(2.0f * -2.0f), tolerance);
}

TEST_F(MODULE_variant_kernel, launches_a_specialization_that_was_loaded_ahead_of_time)
{
    const Stream stream = GetStream();
    const std::vector<std::string> curves = {"Wave", "Wave"};
    const Device& device = stream.GetDevice();
    device.LoadKernels({DeferSpecialization(module_test::AddBent, curves, device)}).Synchronize();
    const Array<float> values(std::vector<float>{0.5f}, stream);
    const Array<float> total = Zeros<float>({1}, stream);
    const auto launches_without_loading = [&] {
        const int32_t loaded_count = device.GetKernelProgress().loaded_count;
        Launch(Specialize(module_test::AddBent, curves), {1, 1, 1}, {values, total}, stream);
        return device.GetKernelProgress().loaded_count == loaded_count;
    };

    EXPECT_TRUE(launches_without_loading());
}

TEST_F(MODULE_variant_kernel, shares_a_file_with_kernels_that_have_no_gradient)
{
    const Array<float> value(std::vector<float>{3.0f}, GetStream());

    Launch(module_test::Double, {1, 1, 1}, {{value.GetPtr()}}, GetStream());

    EXPECT_EQ(value.List(GetStream()), std::vector<float>{6.0f});
}

TEST_F(MODULE_variant_kernel_in_order, loads_the_variant_it_launches_ahead_of_time)
{
    const Stream stream = GetStream();
    const Device& device = stream.GetDevice();
    const Array<float> values(std::vector<float>{0.5f}, stream);
    const Array<float> total = Zeros<float>({1}, stream);
    const auto launch = [&](const std::vector<std::string>& curves) {
        Launch(Specialize(module_test::AddBent, curves), {1, 1, 1}, {values, total}, stream);
    };
    launch({"Parabola", "Wave"});

    const std::vector<std::string> curves = {"Parabola", "Parabola"};
    device.LoadKernels({DeferSpecialization(module_test::AddBent, curves, device)}).Synchronize();
    const int32_t loaded_count = device.GetKernelProgress().loaded_count;
    launch(curves);

    EXPECT_EQ(device.GetKernelProgress().loaded_count, loaded_count);
}

TEST_F(MODULE_variant_kernel_in_order, repeats_sums_and_shared_gradients_bit_for_bit)
{
    const std::vector<float> first = WeighDrawnValues(GetStream()).List(GetStream());

    EXPECT_EQ(WeighDrawnValues(GetStream()).List(GetStream()), first);
    EXPECT_NEAR(first[0], 0.7f * first[1], 1e-3f);
}

TEST_F(MODULE_variant_kernel_in_order, replays_a_captured_step_as_it_runs_eagerly)
{
    const std::vector<float> eager = WeighDrawnValues(GetStream()).List(GetStream());

    ScopedCapture capture(GetStream());
    const WeighedSum captured = WeighDrawnValues(GetStream());
    CaptureLaunch(capture.End(), GetStream());

    EXPECT_EQ(captured.List(GetStream()), eager);
}

TEST_F(MODULE_variant_kernel_in_order, appends_in_thread_order_next_to_sums_of_doubles)
{
    const Stream stream = GetStream();
    const std::vector<double> values = DrawValues<double>();
    std::vector<int32_t> expected;
    for (int32_t item = 0; item < drawn_count; ++item)
        if (values[item] > 0.0)
            expected.push_back(item);

    std::vector<double> sums;
    for (int run = 0; run < 2; ++run)
    {
        const Array<int32_t> kept = Zeros<int32_t>({drawn_count}, stream).WithCount(stream);
        const Array<double> sum = Zeros<double>({1}, stream);
        Launch(
            module_test::KeepPositive,
            {drawn_count, 1, 1},
            {Array<double>(values, stream), kept, sum},
            stream
        );

        std::vector<int32_t> found = kept.List(stream);
        found.resize(kept.GetCount()->List(stream).front());
        EXPECT_EQ(found, expected);
        sums.push_back(sum.List(stream).front());
    }
    EXPECT_EQ(sums[0], sums[1]);
}

TEST_F(MODULE_variant_kernel_in_order, orders_specializations_and_their_gradients)
{
    const Stream stream = GetStream();
    const auto add_bent = Specialize(module_test::AddBent, {"Parabola", "Wave"});
    std::vector<std::vector<float>> runs;
    for (int run = 0; run < 2; ++run)
    {
        const Array<float> values = Track(DrawValues<float>(), stream);
        const Array<float> total = Track({0.0f}, stream);
        Tape tape;
        {
            const ScopedTape recording(tape);
            Launch(add_bent, {drawn_count, 1, 1}, {values, total}, stream);
        }
        tape.Backward(total);
        runs.push_back(ListGrad(values, stream));
        runs.back().push_back(total.List(stream).front());
    }

    EXPECT_EQ(runs[0], runs[1]);
}
