// SPDX-License-Identifier: BSD-3-Clause

#include <cmath>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "chrono_compute/autodiff/optim/Adam.h"
#include "chrono_compute/autodiff/optim/SGD.h"
#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/array/tape/Tape.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Capture.h"
#include "chrono_compute/runtime/types/Vector.h"
#include "support/DeviceTest.h"

using namespace chrono_compute;
using ::testing::FloatNear;
using ::testing::Pointwise;

namespace {

using OPTIM_adam = DeviceTest;
using OPTIM_sgd = DeviceTest;

constexpr int32_t step_count = 3;
constexpr float tolerance = 1e-5f;

const std::vector<float> initial = {1.0f, -2.0f};

std::vector<float> ListStepGrads(int32_t step)
{
    return {0.5f - 0.4f * step, 3.0f + step};
}

template <typename Optimizer>
void TakeSteps(Optimizer& optimizer, const Stream& stream)
{
    for (int32_t step = 0; step < step_count; ++step)
        optimizer.Step({Array<float>(ListStepGrads(step), stream)}, stream);
}

std::vector<float> ExpectAdam(const optim::AdamOptions& options)
{
    std::vector<float> expected;
    for (size_t index = 0; index < initial.size(); ++index)
    {
        double parameter = initial[index];
        double mean = 0.0;
        double square = 0.0;
        for (int32_t step = 0; step < step_count; ++step)
        {
            const double grad = ListStepGrads(step)[index];
            mean = options.mean_decay * mean + (1.0 - options.mean_decay) * grad;
            square = options.square_decay * square + (1.0 - options.square_decay) * grad * grad;

            const double corrected_mean = mean / (1.0 - std::pow(options.mean_decay, step + 1));
            const double corrected_square =
                square / (1.0 - std::pow(options.square_decay, step + 1));
            parameter -= options.learning_rate * corrected_mean /
                         (std::sqrt(corrected_square) + options.epsilon);
        }
        expected.push_back(static_cast<float>(parameter));
    }
    return expected;
}

std::vector<float> ExpectSGD(const optim::SGDOptions& options)
{
    std::vector<float> expected;
    for (size_t index = 0; index < initial.size(); ++index)
    {
        double parameter = initial[index];
        double velocity = 0.0;
        for (int32_t step = 0; step < step_count; ++step)
        {
            const double grad = ListStepGrads(step)[index] + options.weight_decay * parameter;
            velocity =
                step == 0 ? grad : options.momentum * velocity + (1.0 - options.dampening) * grad;
            const double change = options.nesterov ? grad + options.momentum * velocity : velocity;
            parameter -= options.learning_rate * change;
        }
        expected.push_back(static_cast<float>(parameter));
    }
    return expected;
}

template <typename Optimizer, typename Options>
void ExpectReplayMatchesSteps(const Options& options, const Stream& stream)
{
    const Array<float> grads({0.5f, 3.0f}, stream);
    const Array<float> stepped(initial, stream);
    Optimizer eager({stepped}, stream, options);
    for (int32_t step = 0; step < step_count; ++step)
        eager.Step({grads}, stream);

    const Array<float> replayed(initial, stream);
    Optimizer captured({replayed}, stream, options);
    ScopedCapture capture(stream);
    captured.Step({grads}, stream);
    const Graph graph = capture.End();
    for (int32_t step = 0; step < step_count; ++step)
        CaptureLaunch(graph, stream);

    EXPECT_EQ(replayed.List(stream), stepped.List(stream));
}

}  // namespace

TEST_F(OPTIM_adam, follows_the_published_steps)
{
    const Stream stream = GetStream();
    const optim::AdamOptions options = {0.1, 0.8, 0.95, 1e-3};
    const Array<float> parameters(initial, stream);
    optim::Adam adam({parameters}, stream, options);

    TakeSteps(adam, stream);

    EXPECT_THAT(parameters.List(stream), Pointwise(FloatNear(tolerance), ExpectAdam(options)));
}

TEST_F(OPTIM_adam, moves_strided_double_vectors_and_leaves_their_neighbours)
{
    const Stream stream = GetStream();
    const Array<Vec3d> rows({{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}, {7.0, 8.0, 9.0}}, stream);
    const Array<Vec3d> grads({{1.0, -1.0, 2.0}, {-3.0, 1.0, 1.0}}, stream);
    optim::Adam adam({rows[ArraySlice{0, 3, 2}]}, stream, {0.5});

    adam.Step({grads}, stream);

    const std::vector<Vec3d> moved = rows.List(stream);
    EXPECT_NEAR(moved[0].x, 0.5, tolerance);
    EXPECT_NEAR(moved[0].y, 2.5, tolerance);
    EXPECT_NEAR(moved[0].z, 2.5, tolerance);
    EXPECT_EQ(moved[1].x, 4.0);
    EXPECT_NEAR(moved[2].x, 7.5, tolerance);
    EXPECT_NEAR(moved[2].z, 8.5, tolerance);
}

TEST_F(OPTIM_adam, uses_the_gradients_of_every_parameter_array)
{
    const Stream stream = GetStream();
    const Array<float> grads({2.0f}, stream);
    const Array<float> first = Array<float>({1.0f}, stream).WithGrad(grads);
    const Array<float> second = Array<float>({5.0f}, stream).WithGrad(grads);
    optim::Adam adam({first, second}, stream, {0.1});

    adam.Step(stream);
    adam.SetLearningRate(0.2);
    adam.Step(stream);

    EXPECT_NEAR(first.List(stream)[0], 0.7f, tolerance);
    EXPECT_NEAR(second.List(stream)[0], 4.7f, tolerance);
}

TEST_F(OPTIM_adam, starts_over_after_a_reset)
{
    const Stream stream = GetStream();
    const optim::AdamOptions options = {0.1};
    Array<float> parameters(initial, stream);
    optim::Adam adam({parameters}, stream, options);

    TakeSteps(adam, stream);
    adam.Reset(stream);
    parameters.Assign(initial, stream);
    TakeSteps(adam, stream);

    EXPECT_THAT(parameters.List(stream), Pointwise(FloatNear(tolerance), ExpectAdam(options)));
}

TEST_F(OPTIM_adam, replays_a_captured_step_as_it_runs_eagerly)
{
    ExpectReplayMatchesSteps<optim::Adam>(optim::AdamOptions{0.1}, GetStream());
}

TEST_F(OPTIM_adam, refuses_arrays_and_options_it_cannot_use)
{
    const Stream stream = GetStream();
    const Array<float> parameters(initial, stream);
    optim::Adam adam({parameters}, stream);

    EXPECT_THROW(optim::Adam({}, stream), ArgumentError);
    EXPECT_THROW(optim::Adam({Zeros<int32_t, 1>({2}, stream)}, stream), ArgumentError);
    EXPECT_THROW(optim::Adam({parameters}, stream, {0.1, 1.0}), ArgumentError);
    EXPECT_THROW(adam.Step(stream), ArgumentError);
    EXPECT_THROW(adam.Step({}, stream), ArgumentError);
    EXPECT_THROW(adam.Step({Zeros<float, 1>({3}, stream)}, stream), ArgumentError);

    Tape tape;
    const ScopedTape recording(tape);
    EXPECT_THROW(adam.Step({parameters}, stream), ArgumentError);
}

TEST_F(OPTIM_sgd, follows_the_published_steps)
{
    const Stream stream = GetStream();
    const std::vector<optim::SGDOptions> choices = {
        {0.1},
        {0.1, 0.0, 0.0, 0.2},
        {0.1, 0.9, 0.3, 0.2},
        {0.1, 0.9, 0.0, 0.0, true},
    };
    for (const optim::SGDOptions& options : choices)
    {
        Array<float> parameters(initial, stream);
        optim::SGD sgd({parameters}, stream, options);

        TakeSteps(sgd, stream);
        EXPECT_THAT(parameters.List(stream), Pointwise(FloatNear(tolerance), ExpectSGD(options)));

        sgd.Reset(stream);
        parameters.Assign(initial, stream);
        TakeSteps(sgd, stream);
        EXPECT_THAT(parameters.List(stream), Pointwise(FloatNear(tolerance), ExpectSGD(options)));
    }
}

TEST_F(OPTIM_sgd, moves_double_parameters)
{
    const Stream stream = GetStream();
    const Array<double> grads({2.0}, stream);
    const Array<double> plain({1.0}, stream);
    const Array<double> heavy({1.0}, stream);
    optim::SGD descent({plain}, stream, {0.5});
    optim::SGD momentum({heavy}, stream, {0.5, 0.5});

    for (int32_t step = 0; step < 2; ++step)
    {
        descent.Step({grads}, stream);
        momentum.Step({grads}, stream);
    }

    EXPECT_EQ(plain.List(stream)[0], -1.0);
    EXPECT_EQ(heavy.List(stream)[0], -1.5);
}

TEST_F(OPTIM_sgd, replays_a_captured_step_as_it_runs_eagerly)
{
    ExpectReplayMatchesSteps<optim::SGD>(optim::SGDOptions{0.1, 0.9, 0.3}, GetStream());
}

TEST_F(OPTIM_sgd, refuses_options_that_contradict_each_other)
{
    const Stream stream = GetStream();
    const Array<float> parameters(initial, stream);

    EXPECT_THROW(optim::SGD({parameters}, stream, {0.1, -0.5}), ArgumentError);
    EXPECT_THROW(optim::SGD({parameters}, stream, {0.1, 0.0, 0.0, 0.0, true}), ArgumentError);
    EXPECT_THROW(optim::SGD({parameters}, stream, {0.1, 0.9, 0.5, 0.0, true}), ArgumentError);
}
