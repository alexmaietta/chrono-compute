// SPDX-License-Identifier: BSD-3-Clause

#include <cstdint>
#include <optional>
#include <vector>

#include <benchmark/benchmark.h>

#include "chrono_compute/autodiff/Checkpoint.h"
#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/array/tape/Tape.h"
#include "chrono_compute/runtime/module/Launch.h"
#include "chrono_compute/runtime/module/Module.h"
#include "support/DeviceBenchmark.h"

using namespace chrono_compute;

namespace {

constexpr int32_t step_count = 256;

constexpr const char* source = R"slang(
#include "chrono_compute/runtime/array/GradArrayView.h"

[Differentiable]
[shader("compute")]
[numthreads(256, 1, 1)]
void Fall(uniform GradArrayView<Vec3> positions,
          uniform GradArrayView<Vec3> velocities,
          uniform GradArrayView<float> drag,
          uniform GradArrayView<Vec3> next_positions,
          uniform GradArrayView<Vec3> next_velocities,
          uint3 thread: SV_DispatchThreadID)
{
    static const float time_step = 0.01f;
    static const Vec3 gravity = Vec3(0.0f, 0.0f, -9.81f);

    int i = int(thread.x);
    if (i >= Length(positions))
        return;

    Vec3 velocity = velocities[i];
    Vec3 next_velocity = velocity + time_step * (gravity - drag[i] * length(velocity) * velocity);
    next_velocities[i] = next_velocity;
    next_positions[i] = positions[i] + time_step * next_velocity;
}
)slang";

struct FallingBodies {
    explicit FallingBodies(int32_t body_count)
    {
        const Stream stream = BenchmarkDevice::GetStream();
        const std::vector<Vec3> ones(body_count, Vec3{1.0f, 1.0f, 1.0f});
        initial = {
            Array<Vec3>(ones, stream).WithGrad(stream), Array<Vec3>(ones, stream).WithGrad(stream)
        };
        drag = {Array<float>(std::vector<float>(body_count, 0.1f), stream).WithGrad(stream)};
        seed = {Array<Vec3>(ones, stream)};
    }

    void Step(const std::vector<AnyArray>& current, const std::vector<AnyArray>& next) const
    {
        static const Module module(source);
        const uint32_t body_count = static_cast<uint32_t>(current[0].GetSize());
        Launch(
            module.GetKernel("Fall"),
            {body_count, 1, 1},
            {current[0], current[1], drag[0], next[0], next[1]},
            BenchmarkDevice::GetStream()
        );
    }

    std::vector<AnyArray> initial;
    std::vector<AnyArray> drag;
    std::vector<AnyArray> seed;
};

void DifferentiateEveryState(benchmark::State& state)
{
    const Stream stream = BenchmarkDevice::GetStream();
    const FallingBodies bodies(static_cast<int32_t>(state.range(0)));

    std::vector<std::vector<AnyArray>> states = {bodies.initial};
    for (int32_t index = 0; index < step_count; ++index)
        states.push_back(
            {ZerosLike(bodies.initial[0].Detach(), stream).WithGrad(stream),
             ZerosLike(bodies.initial[1].Detach(), stream).WithGrad(stream)}
        );

    TimeWork(state, state.range(0) * step_count, [&] {
        Tape tape;
        {
            const ScopedTape recording(tape);
            for (int32_t index = 0; index < step_count; ++index)
                bodies.Step(states[index], states[index + 1]);
        }
        tape.Zero();
        tape.Backward({{states.back()[0], bodies.seed[0]}});
    });
}

void DifferentiateCheckpoints(benchmark::State& state, std::optional<int32_t> interval)
{
    const Stream stream = BenchmarkDevice::GetStream();
    const FallingBodies bodies(static_cast<int32_t>(state.range(0)));
    const auto step = [&](int32_t,
                          const std::vector<AnyArray>& current,
                          const std::vector<AnyArray>& next) { bodies.Step(current, next); };

    TimeWork(state, state.range(0) * step_count, [&] {
        Tape tape;
        std::vector<AnyArray> last;
        {
            const ScopedTape recording(tape);
            last = autodiff::RunCheckpointed(step, bodies.initial, step_count, stream, {interval});
        }
        tape.Zero();
        tape.Backward({{last[0], bodies.seed[0]}});
    });
}

constexpr auto body_counts = ApplySizes<1 << 10, 1 << 16>;

}  // namespace

BENCHMARK(DifferentiateEveryState)->Apply(body_counts);
BENCHMARK_CAPTURE(DifferentiateCheckpoints, balanced, std::nullopt)->Apply(body_counts);
BENCHMARK_CAPTURE(DifferentiateCheckpoints, every_64, 64)->Apply(body_counts);
