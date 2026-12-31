// SPDX-License-Identifier: BSD-3-Clause

#include <cstdint>
#include <random>
#include <vector>

#include <benchmark/benchmark.h>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/utils/Sort.h"
#include "support/DeviceBenchmark.h"

using namespace chrono_compute;

namespace {

template <typename Key>
void SortPairs(benchmark::State& state)
{
    constexpr uint64_t key_seed = 1234;
    const Stream stream = BenchmarkDevice::GetStream();
    const int32_t count = static_cast<int32_t>(state.range(0));

    std::mt19937_64 random(key_seed);
    std::vector<Key> keys(2 * static_cast<size_t>(count));
    for (Key& key : keys)
        key = static_cast<Key>(random());
    const Array<Key> source_keys(keys, stream);
    const Array<Key> sorted_keys = EmptyLike(source_keys);
    const Array<int32_t> values = Zeros<int32_t>({2 * count}, stream);

    TimeWorkAfterSetup(
        state,
        count,
        [&]() { Copy(sorted_keys, source_keys, stream, 0, 0, count); },
        [&]() { utils::RadixSortPairs(sorted_keys, values, count, stream); }
    );
}

}  // namespace

BENCHMARK(SortPairs<uint32_t>)->Apply(ApplySizes<1 << 16, 1 << 20, 1 << 24>);
BENCHMARK(SortPairs<uint64_t>)->Apply(ApplySizes<1 << 16, 1 << 20, 1 << 24>);
