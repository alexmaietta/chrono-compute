// SPDX-License-Identifier: BSD-3-Clause

#include <array>
#include <cstdint>
#include <vector>

#include <benchmark/benchmark.h>

#include "btest_TEXTURE_texture_kernels.h"
#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "chrono_compute/runtime/texture/Texture.h"
#include "support/DeviceBenchmark.h"

using namespace chrono_compute;

namespace {

constexpr int32_t screen_width = 1024;
constexpr int32_t pixel_count = screen_width * screen_width;
constexpr int32_t texel_channels = 4;

std::array<uint32_t, 3> CoverItems(int64_t count)
{
    return {static_cast<uint32_t>(count), 1, 1};
}

int32_t MeasureSide(const benchmark::State& state)
{
    return static_cast<int32_t>(state.range(0));
}

Array<uint8_t, 3> MakeTexels(int32_t side, const Stream& stream)
{
    constexpr uint32_t texel_stride = 37;
    std::vector<uint8_t> bytes(static_cast<size_t>(side) * side * texel_channels);
    for (size_t index = 0; index < bytes.size(); ++index)
        bytes[index] = static_cast<uint8_t>(index * texel_stride);

    Array<uint8_t, 3> texels = Zeros<uint8_t, 3>({side, side, texel_channels}, stream);
    texels.Assign(bytes, stream);
    return texels;
}

TextureSampling DescribeSampling(TextureMode mode, TextureFilterMode filter_mode)
{
    TextureSampling sampling;
    sampling.mode = mode;
    sampling.filter_mode = filter_mode;
    sampling.mip_filter_mode = filter_mode;
    return sampling;
}

struct SampledTexture {
    TextureMode mode;
    TextureFilterMode filter_mode;
    uint32_t num_mip_levels;
    bool surface_access = false;
};

Texture2D MakeTexture(const benchmark::State& state, const SampledTexture& sampled)
{
    const Stream stream = BenchmarkDevice::GetStream();
    return Texture2D(
        MakeTexels(MeasureSide(state), stream),
        stream,
        {sampled.num_mip_levels, sampled.surface_access},
        DescribeSampling(sampled.mode, sampled.filter_mode)
    );
}

void SampleGrid(benchmark::State& state, SampledTexture sampled)
{
    const Texture2D texture = MakeTexture(state, sampled);
    const Array<float> sums = Empty<float>({pixel_count}, texture.GetDevice());
    const Stream stream = BenchmarkDevice::GetStream();

    TimeWork(state, pixel_count, [&] {
        Launch(
            texture_benchmark::SampleGrid,
            CoverItems(pixel_count),
            {texture, screen_width, sums},
            stream
        );
    });
}

void SampleScattered(benchmark::State& state, SampledTexture sampled)
{
    const Texture2D texture = MakeTexture(state, sampled);
    const Array<float> sums = Empty<float>({pixel_count}, texture.GetDevice());
    const Stream stream = BenchmarkDevice::GetStream();

    TimeWork(state, pixel_count, [&] {
        Launch(
            texture_benchmark::SampleScattered, CoverItems(pixel_count), {texture, sums}, stream
        );
    });
}

void SampleExactGrid(benchmark::State& state, SampledTexture sampled)
{
    const Texture2D texture = MakeTexture(state, sampled);
    const Array<float> sums = Empty<float>({pixel_count}, texture.GetDevice());
    const Stream stream = BenchmarkDevice::GetStream();

    TimeWork(state, pixel_count, [&] {
        Launch(
            texture_benchmark::SampleExactGrid,
            CoverItems(pixel_count),
            {texture, screen_width, sums},
            stream
        );
    });
}

void SampleFootprintGrid(benchmark::State& state, SampledTexture sampled)
{
    const Texture2D texture = MakeTexture(state, sampled);
    const Array<float> sums = Empty<float>({pixel_count}, texture.GetDevice());
    const Stream stream = BenchmarkDevice::GetStream();

    TimeWork(state, pixel_count, [&] {
        Launch(
            texture_benchmark::SampleFootprintGrid,
            CoverItems(pixel_count),
            {texture, screen_width, sums},
            stream
        );
    });
}

void LoadGrid(benchmark::State& state, TextureMode mode)
{
    const Texture2D texture = MakeTexture(state, {mode, TextureFilterMode::Closest, 1});
    const Array<float> sums = Empty<float>({pixel_count}, texture.GetDevice());
    const Stream stream = BenchmarkDevice::GetStream();

    TimeWork(state, pixel_count, [&] {
        Launch(texture_benchmark::LoadGrid, CoverItems(pixel_count), {texture, sums}, stream);
    });
}

void StoreGrid(benchmark::State& state, TextureMode mode)
{
    const Stream stream = BenchmarkDevice::GetStream();
    const int32_t side = MeasureSide(state);
    const int32_t texel_count = side * side;
    const TextureAllocation writable = {1, true};
    const Texture2D texture(
        stream,
        {static_cast<uint32_t>(side),
         static_cast<uint32_t>(side),
         1,
         texel_channels,
         ScalarType::UInt8,
         writable},
        DescribeSampling(mode, TextureFilterMode::Closest)
    );

    TimeWork(state, texel_count, [&] {
        Launch(
            texture_benchmark::StoreGrid, CoverItems(texel_count), {texture, texel_count}, stream
        );
    });
}

void GenerateMips(benchmark::State& state, SampledTexture sampled)
{
    const Stream stream = BenchmarkDevice::GetStream();
    const int32_t side = MeasureSide(state);
    const Texture2D texture = MakeTexture(state, sampled);

    TimeWork(state, int64_t{side} * side, [&] { texture.GenerateMips(stream); });
}

void CopyFromArray(benchmark::State& state, TextureMode mode)
{
    const Stream stream = BenchmarkDevice::GetStream();
    const int32_t side = MeasureSide(state);
    const Array<uint8_t, 3> texels = MakeTexels(side, stream);
    const Texture2D texture = MakeTexture(state, {mode, TextureFilterMode::Linear, 1});

    TimeWork(state, int64_t{side} * side, [&] { texture.CopyFrom(texels, stream); });
}

constexpr auto texture_sides = ApplySizes<256, 1024, 4096>;
constexpr SampledTexture hardware_closest = {TextureMode::Hardware, TextureFilterMode::Closest, 1};
constexpr SampledTexture software_closest = {TextureMode::Software, TextureFilterMode::Closest, 1};
constexpr SampledTexture hardware_linear = {TextureMode::Hardware, TextureFilterMode::Linear, 1};
constexpr SampledTexture software_linear = {TextureMode::Software, TextureFilterMode::Linear, 1};
constexpr SampledTexture hardware_mipmapped = {TextureMode::Hardware, TextureFilterMode::Linear, 0};
constexpr SampledTexture software_mipmapped = {TextureMode::Software, TextureFilterMode::Linear, 0};
constexpr SampledTexture hardware_writable_mipmapped =
    {TextureMode::Hardware, TextureFilterMode::Linear, 0, true};

}  // namespace

BENCHMARK_CAPTURE(SampleGrid, hardware_closest, hardware_closest)->Apply(texture_sides);
BENCHMARK_CAPTURE(SampleGrid, software_closest, software_closest)->Apply(texture_sides);
BENCHMARK_CAPTURE(SampleGrid, hardware_linear, hardware_linear)->Apply(texture_sides);
BENCHMARK_CAPTURE(SampleGrid, software_linear, software_linear)->Apply(texture_sides);
BENCHMARK_CAPTURE(SampleScattered, hardware_linear, hardware_linear)->Apply(texture_sides);
BENCHMARK_CAPTURE(SampleScattered, software_linear, software_linear)->Apply(texture_sides);
BENCHMARK_CAPTURE(SampleExactGrid, hardware_linear, hardware_linear)->Apply(texture_sides);
BENCHMARK_CAPTURE(SampleExactGrid, software_linear, software_linear)->Apply(texture_sides);
BENCHMARK_CAPTURE(SampleFootprintGrid, hardware_mipmapped, hardware_mipmapped)
    ->Apply(texture_sides);
BENCHMARK_CAPTURE(SampleFootprintGrid, software_mipmapped, software_mipmapped)
    ->Apply(texture_sides);
BENCHMARK_CAPTURE(LoadGrid, hardware, TextureMode::Hardware)->Apply(texture_sides);
BENCHMARK_CAPTURE(LoadGrid, software, TextureMode::Software)->Apply(texture_sides);
BENCHMARK_CAPTURE(StoreGrid, hardware, TextureMode::Hardware)->Apply(texture_sides);
BENCHMARK_CAPTURE(StoreGrid, software, TextureMode::Software)->Apply(texture_sides);
BENCHMARK_CAPTURE(GenerateMips, hardware, hardware_mipmapped)->Apply(texture_sides);
BENCHMARK_CAPTURE(GenerateMips, hardware_writable, hardware_writable_mipmapped)
    ->Apply(texture_sides);
BENCHMARK_CAPTURE(GenerateMips, software, software_mipmapped)->Apply(texture_sides);
BENCHMARK_CAPTURE(CopyFromArray, hardware, TextureMode::Hardware)->Apply(texture_sides);
BENCHMARK_CAPTURE(CopyFromArray, software, TextureMode::Software)->Apply(texture_sides);
