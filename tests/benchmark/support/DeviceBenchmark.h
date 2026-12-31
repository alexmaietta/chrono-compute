// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <chrono>
#include <cstdint>
#include <cstdlib>
#include <optional>

#include <benchmark/benchmark.h>

#include "chrono_compute/runtime/device/Device.h"
#include "chrono_compute/runtime/device/Event.h"
#include "chrono_compute/runtime/device/Stream.h"

namespace chrono_compute {

class BenchmarkDevice {
  public:
    static const Device& Get()
    {
        std::optional<Device>& device = Hold();
        if (!device)
            device = ChooseDevice();
        return *device;
    }

    static void Release()
    {
        Hold().reset();
    }

    static Stream GetStream()
    {
        return Get().GetStream();
    }

  private:
    static std::optional<Device>& Hold()
    {
        static std::optional<Device> device;
        return device;
    }

    static Device ChooseDevice()
    {
        const char* const alias = std::getenv("CHRONO_COMPUTE_TEST_DEVICE");
        return alias ? GetDevice(alias) : GetDevice();
    }
};

template <typename Setup, typename Work>
void TimeWorkAfterSetup(
    benchmark::State& state,
    int64_t item_count,
    const Setup& setup,
    const Work& work
)
{
    constexpr int warm_up_count = 2;
    constexpr double seconds_per_millisecond = 1e-3;
    constexpr double milliseconds_per_second = 1e3;
    const Stream stream = BenchmarkDevice::GetStream();

    for (int run = 0; run < warm_up_count; ++run)
    {
        setup();
        work();
    }
    stream.Synchronize();

    const Event start(stream.GetDevice(), {true});
    const Event end(stream.GetDevice(), {true});
    double wall_seconds = 0.0;
    for (auto _ : state)
    {
        setup();
        const auto wall_start = std::chrono::steady_clock::now();
        stream.RecordEvent(start);
        work();
        stream.RecordEvent(end);
        end.Synchronize();
        const std::chrono::duration<double> wall = std::chrono::steady_clock::now() - wall_start;

        wall_seconds += wall.count();
        state.SetIterationTime(GetEventElapsedTime(start, end) * seconds_per_millisecond);
    }

    state.SetItemsProcessed(state.iterations() * item_count);
    state.counters["wall_ms"] = benchmark::Counter(
        wall_seconds * milliseconds_per_second, benchmark::Counter::kAvgIterations
    );
    state.SetLabel(stream.GetDevice().GetAlias());
}

template <typename Work>
void TimeWork(benchmark::State& state, int64_t item_count, const Work& work)
{
    TimeWorkAfterSetup(state, item_count, [] {}, work);
}

template <int64_t... sizes>
void ApplySizes(benchmark::internal::Benchmark* registered)
{
    (registered->Arg(sizes), ...);
    registered->UseManualTime()->Unit(benchmark::kMillisecond);
}

}  // namespace chrono_compute
