// SPDX-License-Identifier: BSD-3-Clause

#include <cstdint>
#include <vector>

#include <benchmark/benchmark.h>

#include "chrono_compute/image/Colors.h"
#include "chrono_compute/runtime/array/Array.h"
#include "support/DeviceBenchmark.h"

using namespace chrono_compute;

namespace {

std::vector<int32_t> GetFrameShape(const benchmark::State& state)
{
    const auto height = static_cast<int32_t>(state.range(0));
    return {height, height * 16 / 9};
}

template <typename T, typename Convert>
void ConvertFrame(benchmark::State& state, const Convert& convert)
{
    const Stream stream = BenchmarkDevice::GetStream();
    const AnyArray frame = Zeros(GetFrameShape(state), dtype_for<T>, stream);
    TimeWork(state, frame.GetSize(), [&] { convert(frame, stream); });
}

template <typename T>
void PackFrame(benchmark::State& state)
{
    ConvertFrame<T>(state, [](const AnyArray& frame, const Stream& stream) {
        image::PackRgb8(frame, stream);
    });
}

void EncodeFrame(benchmark::State& state)
{
    ConvertFrame<Vec4>(state, [](const AnyArray& frame, const Stream& stream) {
        image::EncodeSrgb(frame, stream);
    });
}

void ColorizeDepth(benchmark::State& state)
{
    ConvertFrame<float>(state, [](const AnyArray& frame, const Stream& stream) {
        image::ColorizeScalars(frame, stream);
    });
}

void ColorizeNormals(benchmark::State& state)
{
    ConvertFrame<Vec3>(state, [](const AnyArray& frame, const Stream& stream) {
        image::ColorizeDirections(frame, stream);
    });
}

void ColorizeSegmentation(benchmark::State& state)
{
    ConvertFrame<int32_t>(state, [](const AnyArray& frame, const Stream& stream) {
        image::ColorizeIds(frame, stream);
    });
}

}  // namespace

BENCHMARK(PackFrame<Vec4ub>)->Apply(ApplySizes<1080, 2160>);
BENCHMARK(PackFrame<Vec4h>)->Apply(ApplySizes<1080, 2160>);
BENCHMARK(PackFrame<Vec4>)->Apply(ApplySizes<1080, 2160>);
BENCHMARK(EncodeFrame)->Apply(ApplySizes<1080, 2160>);
BENCHMARK(ColorizeDepth)->Apply(ApplySizes<1080, 2160>);
BENCHMARK(ColorizeNormals)->Apply(ApplySizes<1080, 2160>);
BENCHMARK(ColorizeSegmentation)->Apply(ApplySizes<1080, 2160>);
