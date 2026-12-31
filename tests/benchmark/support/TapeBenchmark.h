// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>

#include <benchmark/benchmark.h>

#include "chrono_compute/runtime/array/AnyArray.h"
#include "chrono_compute/runtime/array/tape/Tape.h"
#include "support/DeviceBenchmark.h"

namespace chrono_compute {

template <typename Forward>
void TimeRecording(benchmark::State& state, int64_t item_count, const Forward& forward)
{
    TimeWork(state, item_count, [&] {
        Tape tape;
        const ScopedTape recording(tape);
        forward();
    });
}

template <typename Forward>
void TimeBackward(
    benchmark::State& state,
    int64_t item_count,
    const AnyArray& result,
    const Forward& forward,
    const TapeOptions& options = {}
)
{
    const Stream stream = BenchmarkDevice::GetStream();
    Tape tape(options);
    {
        const ScopedTape recording(tape);
        forward();
    }
    const AnyArray seed = OnesLike(result.Detach(), stream);

    TimeWorkAfterSetup(
        state, item_count, [&] { tape.Zero(); }, [&] { tape.Backward({{result, seed}}); }
    );
}

}  // namespace chrono_compute
