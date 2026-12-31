// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/math/noise/Sequences.slang"

namespace chrono_compute {

uint FindPixelOrder(uint2 pixel, uint seed)
{
    static const int level_count = 16;
    static const uint quadrant_mask = 3u;

    uint order = 0u;
    for (int level = level_count - 1; level >= 0; --level)
    {
        uint2 bits = (pixel >> uint(level)) & 1u;
        uint quadrant = (bits.y << 1u) | bits.x;
        uint shuffle = CombineHashes(seed ^ uint(level), order) & quadrant_mask;
        order = (order << 2u) | (quadrant ^ shuffle);
    }
    return order;
}

struct PixelSampler {
    uint index;
    uint seed;
    uint dimension;

    __init(uint2 pixel, uint sample_index, uint sample_count, uint seed)
    {
        this.seed = HashPcg(seed);
        index = FindPixelOrder(pixel, this.seed) * sample_count + sample_index;
        dimension = 0u;
    }

    [mutating]
    Vec2 Next2()
    {
        Vec2 pair = SampleOwenSobol(index, CombineHashes(seed, dimension));
        dimension += 1u;
        return pair;
    }

    [mutating]
    float Next()
    {
        return Next2().x;
    }
}

}  // namespace chrono_compute
