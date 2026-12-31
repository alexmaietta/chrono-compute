// SPDX-License-Identifier: BSD-3-Clause

#include <cstdint>
#include <optional>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/autodiff/Checkpoint.h"
#include "chrono_compute/autodiff/GradCheck.h"
#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/array/tape/Tape.h"
#include "chrono_compute/runtime/device/Capture.h"
#include "chrono_compute/runtime/module/Launch.h"
#include "chrono_compute/runtime/module/Module.h"
#include "support/DeviceTest.h"

using namespace chrono_compute;

namespace {

using AUTODIFF_checkpoint = DeviceTest;

constexpr const char* source = R"slang(
#include "chrono_compute/runtime/array/GradArrayView.h"

[Differentiable]
[shader("compute")]
[numthreads(64, 1, 1)]
void Swing(uniform GradArrayView<float> angles,
           uniform GradArrayView<float> speeds,
           uniform ArrayView<int> ticks,
           uniform GradArrayView<float> stiffness,
           uniform float time_step,
           uniform GradArrayView<float> next_angles,
           uniform GradArrayView<float> next_speeds,
           uniform ArrayView<int> next_ticks,
           uint3 thread: SV_DispatchThreadID)
{
    int i = int(thread.x);
    if (i >= Length(angles))
        return;

    float speed = speeds[i] - time_step * stiffness[0] * sin(angles[i]) * (1.0f + 0.1f * ticks[i]);

    next_speeds[i] = speed;
    next_angles[i] = angles[i] + time_step * speed;
    next_ticks[i] = ticks[i] + 1;
}
)slang";

struct Pendulums {
    AnyArray angles;
    AnyArray speeds;
    AnyArray stiffness;
};

Pendulums CreatePendulums(const Stream& stream)
{
    return {
        Array<float>({0.5f, -1.0f}, stream).WithGrad(stream),
        Array<float>({0.2f, 0.1f}, stream).WithGrad(stream),
        Array<float>({2.0f}, stream).WithGrad(stream),
    };
}

autodiff::StepFunction DescribeStep(const AnyArray& stiffness, const Stream& stream)
{
    static const Module module(source);
    constexpr float time_step = 0.2f;
    return [=, kernel = module.GetKernel("Swing")](
               int32_t, const std::vector<AnyArray>& current, const std::vector<AnyArray>& next
           ) {
        Launch(
            kernel,
            {2, 1, 1},
            {current[0], current[1], current[2], stiffness, time_step, next[0], next[1], next[2]},
            stream
        );
    };
}

std::vector<AnyArray> Swing(
    const Pendulums& pendulums,
    int32_t step_count,
    std::optional<int32_t> interval,
    const Stream& stream
)
{
    const AnyArray ticks = Zeros<int32_t, 1>({2}, stream);
    return autodiff::RunCheckpointed(
        DescribeStep(pendulums.stiffness, stream),
        {pendulums.angles, pendulums.speeds, ticks},
        step_count,
        stream,
        {interval}
    );
}

AnyArray SwingWithoutCheckpoints(
    const Pendulums& pendulums,
    int32_t step_count,
    const Stream& stream
)
{
    const autodiff::StepFunction step = DescribeStep(pendulums.stiffness, stream);
    std::vector<AnyArray> current = {
        pendulums.angles, pendulums.speeds, Zeros<int32_t, 1>({2}, stream)
    };
    for (int32_t index = 0; index < step_count; ++index)
    {
        const std::vector<AnyArray> next = {
            Zeros<float, 1>({2}, stream).WithGrad(stream),
            Zeros<float, 1>({2}, stream).WithGrad(stream),
            Zeros<int32_t, 1>({2}, stream)
        };
        step(index, current, next);
        current = next;
    }
    return current[0];
}

std::vector<float> ListGrads(const Pendulums& pendulums, const Stream& stream)
{
    std::vector<float> grads;
    for (const AnyArray& array : {pendulums.angles, pendulums.speeds, pendulums.stiffness})
    {
        const std::vector<float> grad = Array<float>(*array.GetGrad()).List(stream);
        grads.insert(grads.end(), grad.begin(), grad.end());
    }
    return grads;
}

std::vector<float> DifferentiateSwing(
    int32_t step_count,
    std::optional<int32_t> interval,
    const Stream& stream
)
{
    const Pendulums pendulums = CreatePendulums(stream);

    Tape tape;
    std::vector<AnyArray> final_states;
    {
        const ScopedTape recording(tape);
        final_states = Swing(pendulums, step_count, interval, stream);
    }
    tape.Backward({{final_states[0], Ones<float, 1>({2}, stream)}});
    return ListGrads(pendulums, stream);
}

}  // namespace

TEST_F(AUTODIFF_checkpoint, gives_the_same_gradient_as_a_tape_of_every_step)
{
    constexpr int32_t step_count = 7;
    const Stream stream = GetStream();
    const Pendulums pendulums = CreatePendulums(stream);

    Tape tape;
    std::optional<AnyArray> angles;
    {
        const ScopedTape recording(tape);
        angles = SwingWithoutCheckpoints(pendulums, step_count, stream);
    }
    tape.Backward({{*angles, Ones<float, 1>({2}, stream)}});
    const std::vector<float> expected = ListGrads(pendulums, stream);

    EXPECT_EQ(DifferentiateSwing(step_count, std::nullopt, stream), expected);
    EXPECT_EQ(DifferentiateSwing(step_count, 1, stream), expected);
    EXPECT_EQ(DifferentiateSwing(step_count, 2, stream), expected);
    EXPECT_EQ(DifferentiateSwing(step_count, 100, stream), expected);
}

TEST_F(AUTODIFF_checkpoint, matches_finite_differences)
{
    const Stream stream = GetStream();
    const Pendulums pendulums = CreatePendulums(stream);
    const auto swing = [&](const std::vector<AnyArray>& inputs) {
        const std::vector<AnyArray> states =
            Swing({inputs[0], inputs[1], inputs[2]}, 5, std::nullopt, stream);
        return std::vector<AnyArray>{states[0], states[1]};
    };

    autodiff::GradCheck(swing, {pendulums.angles, pendulums.speeds, pendulums.stiffness}, stream);
}

TEST_F(AUTODIFF_checkpoint, runs_the_steps_and_leaves_the_initial_state)
{
    const Stream stream = GetStream();
    const Pendulums pendulums = CreatePendulums(stream);

    const std::vector<AnyArray> states = Swing(pendulums, 3, std::nullopt, stream);

    const AnyArray expected = SwingWithoutCheckpoints(pendulums, 3, stream);
    EXPECT_EQ(Array<float>(states[0]).List(stream), Array<float>(expected).List(stream));
    EXPECT_EQ(Array<int32_t>(states[2]).List(stream), (std::vector<int32_t>{3, 3}));
    EXPECT_EQ(Array<float>(pendulums.angles).List(stream), (std::vector<float>{0.5f, -1.0f}));
}

TEST_F(AUTODIFF_checkpoint, joins_the_launches_around_it_and_clears_every_gradient)
{
    const Stream stream = GetStream();
    const Pendulums pendulums = CreatePendulums(stream);
    Tape tape;
    std::vector<AnyArray> second;
    {
        const ScopedTape recording(tape);
        const std::vector<AnyArray> first = Swing(pendulums, 3, 2, stream);
        second = Swing({first[0], first[1], pendulums.stiffness}, 2, 2, stream);
    }
    const std::vector<TapeSeed> seeds = {{second[0], Ones<float, 1>({2}, stream)}};
    tape.Backward(seeds);
    const std::vector<float> grads = ListGrads(pendulums, stream);

    tape.Zero();
    EXPECT_EQ(ListGrads(pendulums, stream), std::vector<float>(5, 0.0f));
    tape.Backward(seeds);
    EXPECT_EQ(ListGrads(pendulums, stream), grads);
}

TEST_F(AUTODIFF_checkpoint, replays_a_captured_run_as_it_runs_eagerly)
{
    const Stream stream = GetStream();
    const std::vector<float> eager = DifferentiateSwing(5, 2, stream);
    const Pendulums pendulums = CreatePendulums(stream);

    ScopedCapture capture(stream);
    {
        Tape tape;
        std::vector<AnyArray> states;
        {
            const ScopedTape recording(tape);
            states = Swing(pendulums, 5, 2, stream);
        }
        tape.Backward({{states[0], Ones<float, 1>({2}, stream)}});
    }
    CaptureLaunch(capture.End(), stream);

    EXPECT_EQ(ListGrads(pendulums, stream), eager);
}

TEST_F(AUTODIFF_checkpoint, needs_a_state_a_step_and_an_interval)
{
    const Stream stream = GetStream();
    const Pendulums pendulums = CreatePendulums(stream);
    const autodiff::StepFunction step = DescribeStep(pendulums.stiffness, stream);

    EXPECT_THROW(autodiff::RunCheckpointed(step, {}, 1, stream), ArgumentError);
    EXPECT_THROW(Swing(pendulums, 0, std::nullopt, stream), ArgumentError);
    EXPECT_THROW(Swing(pendulums, 1, 0, stream), ArgumentError);
}
