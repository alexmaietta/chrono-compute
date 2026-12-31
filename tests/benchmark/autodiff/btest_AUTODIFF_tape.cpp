// SPDX-License-Identifier: BSD-3-Clause

#include <cstddef>
#include <cstdint>
#include <vector>

#include <benchmark/benchmark.h>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/array/tape/Tape.h"
#include "chrono_compute/runtime/device/Capture.h"
#include "chrono_compute/runtime/module/Launch.h"
#include "chrono_compute/runtime/module/Module.h"
#include "chrono_compute/runtime/utils/Reduce.h"
#include "support/DeviceBenchmark.h"
#include "support/TapeBenchmark.h"

using namespace chrono_compute;

namespace {

constexpr int32_t chain_length = 256;

constexpr const char* source = R"slang(
#include "chrono_compute/runtime/array/GradArrayView.h"

[Differentiable]
[shader("compute")]
[numthreads(256, 1, 1)]
void Swing(uniform GradArrayView<float> angles,
           uniform GradArrayView<float> next_angles,
           uint3 thread: SV_DispatchThreadID)
{
    int i = int(thread.x);
    if (i < Length(angles))
        next_angles[i] = angles[i] - 0.01f * sin(angles[i]);
}

[Differentiable]
[shader("compute")]
[numthreads(256, 1, 1)]
void Scale(uniform GradArrayView<float> angles,
           uniform GradArrayView<float> factor,
           uniform GradArrayView<float> next_angles,
           uint3 thread: SV_DispatchThreadID)
{
    int i = int(thread.x);
    if (i < Length(angles))
        next_angles[i] = factor[0] * angles[i];
}
)slang";

Kernel GetKernel(const char* name)
{
    static const Module module(source);
    return module.GetKernel(name);
}

int32_t GetCount(const benchmark::State& state)
{
    return static_cast<int32_t>(state.range(0));
}

AnyArray TrackAngles(int32_t count)
{
    const Stream stream = BenchmarkDevice::GetStream();
    return Array<float>(std::vector<float>(count, 0.5f), stream).WithGrad(stream);
}

struct SwingStep {
    explicit SwingStep(int32_t count)
        : angles(TrackAngles(count)),
          next_angles(TrackAngles(count))
    {
    }

    void Run() const
    {
        const uint32_t count = static_cast<uint32_t>(angles.GetSize());
        Launch(
            GetKernel("Swing"), {count, 1, 1}, {angles, next_angles}, BenchmarkDevice::GetStream()
        );
    }

    AnyArray angles;
    AnyArray next_angles;
};

struct SwingChain {
    explicit SwingChain(int32_t count)
    {
        for (int32_t index = 0; index <= chain_length; ++index)
            states.push_back(TrackAngles(count));
    }

    void Run() const
    {
        const Kernel swing = GetKernel("Swing");
        const uint32_t count = static_cast<uint32_t>(states[0].GetSize());
        for (size_t index = 0; index + 1 < states.size(); ++index)
            Launch(
                swing,
                {count, 1, 1},
                {states[index], states[index + 1]},
                BenchmarkDevice::GetStream()
            );
    }

    std::vector<AnyArray> states;
};

void RunKernel(benchmark::State& state)
{
    const SwingStep step(GetCount(state));
    TimeWork(state, state.range(0), [&] { step.Run(); });
}

void RecordKernel(benchmark::State& state)
{
    const SwingStep step(GetCount(state));
    TimeRecording(state, state.range(0), [&] { step.Run(); });
}

void PlayKernelBackward(benchmark::State& state, TapeOptions options)
{
    const SwingStep step(GetCount(state));
    TimeBackward(state, state.range(0), step.next_angles, [&] { step.Run(); }, options);
}

void PlaySharedFactorBackward(benchmark::State& state)
{
    const SwingStep step(GetCount(state));
    const AnyArray factor = TrackAngles(1);
    const uint32_t count = static_cast<uint32_t>(state.range(0));
    TimeBackward(state, state.range(0), step.next_angles, [&] {
        Launch(
            GetKernel("Scale"),
            {count, 1, 1},
            {step.angles, factor, step.next_angles},
            BenchmarkDevice::GetStream()
        );
    });
}

void PlaySumBackward(benchmark::State& state)
{
    const AnyArray values = TrackAngles(GetCount(state));
    const AnyArray total = TrackAngles(1);
    TimeBackward(state, state.range(0), total, [&] {
        utils::ArraySum(values, total, BenchmarkDevice::GetStream());
    });
}

void RunChain(benchmark::State& state)
{
    const SwingChain chain(GetCount(state));
    TimeWork(state, chain_length, [&] { chain.Run(); });
}

void RecordChain(benchmark::State& state)
{
    const SwingChain chain(GetCount(state));
    TimeRecording(state, chain_length, [&] { chain.Run(); });
}

void PlayChainBackward(benchmark::State& state, TapeOptions options)
{
    const SwingChain chain(GetCount(state));
    TimeBackward(state, chain_length, chain.states.back(), [&] { chain.Run(); }, options);
}

void ReplayChainGradient(benchmark::State& state)
{
    const Stream stream = BenchmarkDevice::GetStream();
    const SwingChain chain(GetCount(state));
    const AnyArray seed = OnesLike(chain.states.back().Detach(), stream);

    ScopedCapture capture(stream);
    Tape tape;
    {
        const ScopedTape recording(tape);
        chain.Run();
    }
    tape.Backward({{chain.states.back(), seed}});
    tape.Zero();
    const Graph graph = capture.End();

    TimeWork(state, chain_length, [&] { CaptureLaunch(graph, stream); });
}

constexpr auto kernel_sizes = ApplySizes<1 << 16, 1 << 20, 1 << 22>;
constexpr auto chain_sizes = ApplySizes<64, 1 << 16>;

}  // namespace

BENCHMARK(RunKernel)->Apply(kernel_sizes);
BENCHMARK(RecordKernel)->Apply(kernel_sizes);
BENCHMARK_CAPTURE(PlayKernelBackward, unchecked, TapeOptions{})->Apply(kernel_sizes);
BENCHMARK_CAPTURE(PlayKernelBackward, checked, TapeOptions{true})->Apply(kernel_sizes);
BENCHMARK(PlaySharedFactorBackward)->Apply(kernel_sizes);
BENCHMARK(PlaySumBackward)->Apply(kernel_sizes);
BENCHMARK(RunChain)->Apply(chain_sizes);
BENCHMARK(RecordChain)->Apply(chain_sizes);
BENCHMARK_CAPTURE(PlayChainBackward, unchecked, TapeOptions{})->Apply(chain_sizes);
BENCHMARK_CAPTURE(PlayChainBackward, checked, TapeOptions{true})->Apply(chain_sizes);
BENCHMARK(ReplayChainGradient)->Apply(chain_sizes);
