// SPDX-License-Identifier: BSD-3-Clause

#include <cstdint>
#include <vector>

#include <benchmark/benchmark.h>

#include "chrono_compute/autodiff/optim/Adam.h"
#include "chrono_compute/autodiff/optim/SGD.h"
#include "chrono_compute/runtime/array/Array.h"
#include "support/DeviceBenchmark.h"

using namespace chrono_compute;

namespace {

constexpr int32_t small_array_size = 64;

std::vector<AnyArray> TrackParameters(int32_t array_count, int32_t size)
{
    const Stream stream = BenchmarkDevice::GetStream();
    std::vector<AnyArray> parameters;
    for (int32_t index = 0; index < array_count; ++index)
        parameters.push_back(Ones<float, 1>({size}, stream).WithGrad(stream));
    return parameters;
}

template <typename Optimizer, typename Options>
void StepLargeArray(benchmark::State& state, Options options)
{
    const Stream stream = BenchmarkDevice::GetStream();
    Optimizer optimizer(TrackParameters(1, static_cast<int32_t>(state.range(0))), stream, options);
    TimeWork(state, state.range(0), [&] { optimizer.Step(stream); });
}

template <typename Optimizer, typename Options>
void StepSmallArrays(benchmark::State& state, Options options)
{
    const Stream stream = BenchmarkDevice::GetStream();
    Optimizer optimizer(
        TrackParameters(static_cast<int32_t>(state.range(0)), small_array_size), stream, options
    );
    TimeWork(state, state.range(0), [&] { optimizer.Step(stream); });
}

constexpr auto large_sizes = ApplySizes<1 << 16, 1 << 20, 1 << 24>;
constexpr auto array_counts = ApplySizes<16, 256>;

}  // namespace

BENCHMARK_CAPTURE(StepLargeArray<optim::Adam>, adam, optim::AdamOptions{})->Apply(large_sizes);
BENCHMARK_CAPTURE(StepLargeArray<optim::SGD>, sgd, optim::SGDOptions{})->Apply(large_sizes);
BENCHMARK_CAPTURE(StepLargeArray<optim::SGD>, momentum, optim::SGDOptions{1e-3, 0.9})
    ->Apply(large_sizes);
BENCHMARK_CAPTURE(StepSmallArrays<optim::Adam>, adam, optim::AdamOptions{})->Apply(array_counts);
BENCHMARK_CAPTURE(StepSmallArrays<optim::SGD>, momentum, optim::SGDOptions{1e-3, 0.9})
    ->Apply(array_counts);
