// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cmath>
#include <cstdint>
#include <random>
#include <vector>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/types/Vector.h"
#include "chrono_compute/spatial/heightfield/Heightfield.h"

namespace chrono_compute {

inline std::vector<Vec3> MakeRandomPoints(int64_t count, float extent, uint32_t seed)
{
    std::mt19937 generator(seed);
    std::uniform_real_distribution<float> coordinate(-extent, extent);

    std::vector<Vec3> points(static_cast<size_t>(count));
    for (Vec3& point : points)
        point = {coordinate(generator), coordinate(generator), coordinate(generator)};
    return points;
}

struct SurfaceMesh {
    Array<Vec3> points;
    Array<int32_t> indices;

    int64_t CountFaces() const
    {
        return static_cast<int64_t>(indices.GetSize() / 3);
    }
};

inline float FindBumpyRadius(float polar, float azimuth)
{
    constexpr float bump_height = 0.05f;
    constexpr float ripple_height = 0.01f;
    const float bumps = std::sin(7.0f * polar) * std::cos(5.0f * azimuth);
    const float ripples = std::sin(41.0f * polar) * std::sin(37.0f * azimuth);
    return 1.0f + bump_height * bumps + ripple_height * ripples;
}

inline SurfaceMesh MakeBumpySphere(int32_t rows, const Stream& stream)
{
    constexpr float pi = 3.14159265358979f;
    const int32_t columns = 2 * rows;

    std::vector<Vec3> points;
    for (int32_t row = 0; row <= rows; ++row)
    {
        for (int32_t column = 0; column < columns; ++column)
        {
            const float polar = pi * static_cast<float>(row) / static_cast<float>(rows);
            const float azimuth =
                2.0f * pi * static_cast<float>(column) / static_cast<float>(columns);
            const float radius = FindBumpyRadius(polar, azimuth);
            points.push_back(
                {radius * std::sin(polar) * std::cos(azimuth),
                 radius * std::sin(polar) * std::sin(azimuth),
                 radius * std::cos(polar)}
            );
        }
    }

    std::vector<int32_t> indices;
    for (int32_t row = 0; row < rows; ++row)
    {
        for (int32_t column = 0; column < columns; ++column)
        {
            const int32_t a = row * columns + column;
            const int32_t b = row * columns + (column + 1) % columns;
            const int32_t c = a + columns;
            const int32_t d = b + columns;
            indices.insert(indices.end(), {a, c, d, a, d, b});
        }
    }
    return {Array<Vec3>(points, stream), Array<int32_t>(indices, stream)};
}

inline float FindTerrainHeight(float x, float y)
{
    constexpr float hill_height = 0.15f;
    constexpr float ripple_height = 0.01f;
    const float hills = std::sin(3.0f * x) * std::cos(2.0f * y);
    const float ripples = std::sin(41.0f * x) * std::sin(37.0f * y);
    return hill_height * hills + ripple_height * ripples;
}

struct TerrainTiles {
    int32_t tile_count;
    int32_t cells;
    float width;

    float GetSpacing() const
    {
        return width / static_cast<float>(cells);
    }

    std::vector<Vec3> ListPoints(int32_t tile) const
    {
        const float offset = width * static_cast<float>(tile);
        std::vector<Vec3> points;
        for (int32_t row = 0; row <= cells; ++row)
        {
            for (int32_t column = 0; column <= cells; ++column)
            {
                const float x = GetSpacing() * static_cast<float>(column) - 0.5f * width;
                const float y = GetSpacing() * static_cast<float>(row) - 0.5f * width;
                points.push_back({x, y, FindTerrainHeight(x + offset, y)});
            }
        }
        return points;
    }

    Heightfield MakeHeightfield(
        const Stream& stream,
        HeightfieldCasting casting = HeightfieldCasting::March
    ) const
    {
        std::vector<float> heights;
        for (int32_t tile = 0; tile < tile_count; ++tile)
            for (const Vec3& point : ListPoints(tile))
                heights.push_back(point.z);

        Array<float, 3> pool =
            Empty<float, 3>({tile_count, cells + 1, cells + 1}, stream.GetDevice());
        pool.Assign(heights, stream);
        return Heightfield(pool, {GetSpacing(), GetSpacing()}, stream, {0, casting});
    }

    SurfaceMesh MakeSurface(int32_t tile, const Stream& stream) const
    {
        std::vector<int32_t> indices;
        for (int32_t row = 0; row < cells; ++row)
        {
            for (int32_t column = 0; column < cells; ++column)
            {
                const int32_t start = row * (cells + 1) + column;
                const int32_t end = start + cells + 2;
                indices.insert(indices.end(), {start, start + 1, end, start, end, end - 1});
            }
        }
        return {Array<Vec3>(ListPoints(tile), stream), Array<int32_t>(indices, stream)};
    }
};

}  // namespace chrono_compute
