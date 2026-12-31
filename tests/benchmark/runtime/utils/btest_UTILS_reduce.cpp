// SPDX-License-Identifier: BSD-3-Clause

#include <cstdint>
#include <vector>

#include <benchmark/benchmark.h>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/utils/Reduce.h"
#include "support/DeviceBenchmark.h"

using namespace chrono_compute;

namespace {

template <typename T>
void SumArray(benchmark::State& state)
{
    const Stream stream = BenchmarkDevice::GetStream();
    const int32_t count = static_cast<int32_t>(state.range(0));
    const Array<T> values(std::vector<T>(count, T{1}), stream);
    const Array<T> total = Zeros<T>({1}, stream);

    TimeWork(state, count, [&]() { utils::ArraySum(values, total, stream); });
}

}  // namespace

BENCHMARK(SumArray<float>)->Apply(ApplySizes<1 << 16, 1 << 20, 1 << 24>);
BENCHMARK(SumArray<double>)->Apply(ApplySizes<1 << 16, 1 << 20, 1 << 24>);
