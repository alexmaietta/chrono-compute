// SPDX-License-Identifier: BSD-3-Clause

#include <cstdint>
#include <vector>

#include <benchmark/benchmark.h>

#include "btest_HEIGHTFIELD_heightfield_kernels.h"
#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "chrono_compute/runtime/module/Specialize.h"
#include "chrono_compute/spatial/heightfield/Heightfield.h"
#include "chrono_compute/spatial/mesh/Mesh.h"
#include "support/BenchmarkGeometry.h"
#include "support/DeviceBenchmark.h"

using namespace chrono_compute;

namespace {

constexpr int32_t image_width = 1024;
constexpr int32_t pixel_count = image_width * image_width;
constexpr int32_t probe_count = 1 << 18;
constexpr int32_t tile_cells = 64;
constexpr Vec3 straight_down = {0.0f, 0.0f, 0.0f};
constexpr Vec3 slanted = {0.9f, 0.4f, 0.0f};

TerrainTiles DescribeTiles(int32_t tile_count, int32_t cells)
{
    constexpr float terrain_width = 4.0f;
    return {tile_count, cells, terrain_width};
}

TerrainTiles DescribeGround(const benchmark::State& state)
{
    return DescribeTiles(1, static_cast<int32_t>(state.range(0)));
}

int64_t CountFaces(const TerrainTiles& terrain)
{
    return int64_t{2} * terrain.cells * terrain.cells;
}

struct HeightfieldGround {
    static constexpr const char* type = "HeightfieldTerrain";
    Heightfield geometry;

    explicit HeightfieldGround(const TerrainTiles& terrain)
        : geometry(terrain.MakeHeightfield(BenchmarkDevice::GetStream()))
    {
    }
};

struct MeshGround {
    static constexpr const char* type = "MeshTerrain";
    Mesh geometry;

    explicit MeshGround(const TerrainTiles& terrain)
        : MeshGround(terrain.MakeSurface(0, BenchmarkDevice::GetStream()))
    {
    }

    explicit MeshGround(const SurfaceMesh& surface)
        : geometry(surface.points, surface.indices, BenchmarkDevice::GetStream())
    {
    }
};

Array<Vec3> MakeProbes()
{
    constexpr float probe_extent = 1.0f;
    constexpr uint32_t probe_seed = 79;
    return {MakeRandomPoints(probe_count, probe_extent, probe_seed), BenchmarkDevice::GetStream()};
}

void BuildHeightfield(benchmark::State& state)
{
    const Stream stream = BenchmarkDevice::GetStream();
    const TerrainTiles terrain = DescribeGround(state);
    const Heightfield source = terrain.MakeHeightfield(stream);

    TimeWork(state, CountFaces(terrain), [&] {
        Heightfield(source.GetHeights(), source.GetSpacing(), stream);
    });
}

void BuildMesh(benchmark::State& state)
{
    const Stream stream = BenchmarkDevice::GetStream();
    const TerrainTiles terrain = DescribeGround(state);
    const SurfaceMesh surface = terrain.MakeSurface(0, stream);

    TimeWork(state, CountFaces(terrain), [&] { Mesh(surface.points, surface.indices, stream); });
}

template <typename Ground>
void RefitGround(benchmark::State& state)
{
    const Stream stream = BenchmarkDevice::GetStream();
    const TerrainTiles terrain = DescribeGround(state);
    Ground ground(terrain);

    TimeWork(state, CountFaces(terrain), [&] { ground.geometry.Refit(stream); });
}

void RefitTiles(benchmark::State& state)
{
    const auto tile_count = static_cast<int32_t>(state.range(0));
    const Stream stream = BenchmarkDevice::GetStream();
    Heightfield heightfield = DescribeTiles(tile_count, tile_cells).MakeHeightfield(stream);

    TimeWork(state, tile_count, [&] { heightfield.Refit(stream); });
}

void RefitTileRegions(benchmark::State& state)
{
    constexpr int32_t region_length = 8;
    constexpr int32_t first_post = 20;
    const auto tile_count = static_cast<int32_t>(state.range(0));
    const Stream stream = BenchmarkDevice::GetStream();
    Heightfield heightfield = DescribeTiles(tile_count, tile_cells).MakeHeightfield(stream);
    std::vector<HeightfieldRegion> listed;
    for (int32_t tile = 0; tile < tile_count; ++tile)
        listed.push_back({tile, first_post, first_post, region_length, region_length});
    const Array<HeightfieldRegion> regions(listed, stream);

    TimeWork(state, tile_count, [&] {
        heightfield.RefitRegions(regions, region_length, region_length, stream);
    });
}

void RefitGroundRegion(benchmark::State& state)
{
    constexpr int32_t ground_cells = 4096;
    const auto length = static_cast<int32_t>(state.range(0));
    const Stream stream = BenchmarkDevice::GetStream();
    Heightfield heightfield = DescribeTiles(1, ground_cells).MakeHeightfield(stream);
    const HeightfieldRegion region = {0, 0, 0, length, length};

    TimeWork(state, int64_t{length} * length, [&] { heightfield.RefitRegion(region, stream); });
}

template <typename Ground>
void FindClosestHits(benchmark::State& state, const Vec3& slant)
{
    const Stream stream = BenchmarkDevice::GetStream();
    const Ground ground(DescribeGround(state));
    const Array<float> depths = Empty<float>({pixel_count}, stream.GetDevice());
    const auto kernel = Specialize(heightfield_benchmark::FindClosestHits, {Ground::type});

    TimeWork(state, pixel_count, [&] {
        Launch(
            kernel,
            {pixel_count, 1, 1},
            {ground.geometry.GetId(), image_width, slant, depths},
            stream
        );
    });
}

template <typename Ground>
void FindAnyHits(benchmark::State& state)
{
    const Stream stream = BenchmarkDevice::GetStream();
    const Ground ground(DescribeGround(state));
    const Array<int32_t> blocked = Empty<int32_t>({pixel_count}, stream.GetDevice());
    const auto kernel = Specialize(heightfield_benchmark::FindAnyHits, {Ground::type});

    TimeWork(state, pixel_count, [&] {
        Launch(
            kernel,
            {pixel_count, 1, 1},
            {ground.geometry.GetId(), image_width, slanted, blocked},
            stream
        );
    });
}

template <typename Ground>
void FindClosestPoints(benchmark::State& state)
{
    const Stream stream = BenchmarkDevice::GetStream();
    const Ground ground(DescribeGround(state));
    const Array<Vec3> probes = MakeProbes();
    const Array<int32_t> faces = Empty<int32_t>({probe_count}, stream.GetDevice());
    const auto kernel = Specialize(heightfield_benchmark::FindClosestPoints, {Ground::type});

    TimeWork(state, probe_count, [&] {
        Launch(kernel, {probe_count, 1, 1}, {ground.geometry.GetId(), probes, faces}, stream);
    });
}

template <typename Ground>
void CountFacesInBoxes(benchmark::State& state)
{
    constexpr float half_size = 0.05f;
    const Stream stream = BenchmarkDevice::GetStream();
    const Ground ground(DescribeGround(state));
    const Array<Vec3> probes = MakeProbes();
    const Array<int32_t> counts = Empty<int32_t>({probe_count}, stream.GetDevice());
    const auto kernel = Specialize(heightfield_benchmark::CountFacesInBoxes, {Ground::type});

    TimeWork(state, probe_count, [&] {
        Launch(
            kernel,
            {probe_count, 1, 1},
            {ground.geometry.GetId(), probes, half_size, counts},
            stream
        );
    });
}

void EvaluateHeights(benchmark::State& state)
{
    const Stream stream = BenchmarkDevice::GetStream();
    const HeightfieldGround ground(DescribeGround(state));
    const Array<Vec3> probes = MakeProbes();
    const Array<float> heights = Empty<float>({probe_count}, stream.GetDevice());

    TimeWork(state, probe_count, [&] {
        Launch(
            heightfield_benchmark::EvaluateHeights,
            {probe_count, 1, 1},
            {ground.geometry.GetId(), probes, heights},
            stream
        );
    });
}

constexpr auto tile_counts = ApplySizes<1, 64, 4096>;
constexpr auto region_lengths = ApplySizes<16, 256, 4097>;
constexpr auto grid_sizes = ApplySizes<64, 512>;

}  // namespace

BENCHMARK(BuildHeightfield)->Apply(grid_sizes);
BENCHMARK(BuildMesh)->Apply(grid_sizes);
BENCHMARK_TEMPLATE(RefitGround, HeightfieldGround)->Apply(grid_sizes);
BENCHMARK_TEMPLATE(RefitGround, MeshGround)->Apply(grid_sizes);
BENCHMARK(RefitTiles)->Apply(tile_counts);
BENCHMARK(RefitTileRegions)->Apply(tile_counts);
BENCHMARK(RefitGroundRegion)->Apply(region_lengths);
BENCHMARK_TEMPLATE1_CAPTURE(FindClosestHits, HeightfieldGround, straight_down, straight_down)
    ->Apply(grid_sizes);
BENCHMARK_TEMPLATE1_CAPTURE(FindClosestHits, MeshGround, straight_down, straight_down)
    ->Apply(grid_sizes);
BENCHMARK_TEMPLATE1_CAPTURE(FindClosestHits, HeightfieldGround, slanted, slanted)
    ->Apply(grid_sizes);
BENCHMARK_TEMPLATE1_CAPTURE(FindClosestHits, MeshGround, slanted, slanted)->Apply(grid_sizes);
BENCHMARK_TEMPLATE(FindAnyHits, HeightfieldGround)->Apply(grid_sizes);
BENCHMARK_TEMPLATE(FindAnyHits, MeshGround)->Apply(grid_sizes);
BENCHMARK_TEMPLATE(FindClosestPoints, HeightfieldGround)->Apply(grid_sizes);
BENCHMARK_TEMPLATE(FindClosestPoints, MeshGround)->Apply(grid_sizes);
BENCHMARK_TEMPLATE(CountFacesInBoxes, HeightfieldGround)->Apply(grid_sizes);
BENCHMARK_TEMPLATE(CountFacesInBoxes, MeshGround)->Apply(grid_sizes);
BENCHMARK(EvaluateHeights)->Apply(grid_sizes);
