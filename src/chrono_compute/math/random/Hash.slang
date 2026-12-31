// SPDX-License-Identifier: BSD-3-Clause

#pragma once

namespace chrono_compute {

static const uint hash_lane_multiplier = 1664525u;
static const uint hash_lane_increment = 1013904223u;
static const uint hash_lane_shift = 16u;

uint HashPcg(uint value)
{
    static const uint multiplier = 747796405u;
    static const uint increment = 2891336453u;
    static const uint output_multiplier = 277803737u;
    static const uint rotation_shift = 28u;
    static const uint rotation_base = 4u;
    static const uint output_shift = 22u;

    uint state = value * multiplier + increment;
    uint rotation = (state >> rotation_shift) + rotation_base;
    uint word = ((state >> rotation) ^ state) * output_multiplier;
    return (word >> output_shift) ^ word;
}

uint3 MixLanes(uint3 value)
{
    uint3 v = value;
    v.x += v.y * v.z;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    return v;
}

uint4 MixLanes(uint4 value)
{
    uint4 v = value;
    v.x += v.y * v.w;
    v.y += v.z * v.x;
    v.z += v.x * v.y;
    v.w += v.y * v.z;
    return v;
}

uint3 HashPcg(uint3 value)
{
    uint3 v = MixLanes(value * hash_lane_multiplier + hash_lane_increment);
    return MixLanes(v ^ (v >> hash_lane_shift));
}

uint4 HashPcg(uint4 value)
{
    uint4 v = MixLanes(value * hash_lane_multiplier + hash_lane_increment);
    return MixLanes(v ^ (v >> hash_lane_shift));
}

uint CombineHashes(uint seed, uint value)
{
    return HashPcg(seed ^ HashPcg(value));
}

float MapBitsToUnit(uint bits)
{
    static const float mantissa_scale = 5.9604644775390625e-8;
    return float(bits >> 8) * mantissa_scale;
}

float MapBitsToSignedUnit(uint bits)
{
    return 2.0 * MapBitsToUnit(bits) - 1.0;
}

}  // namespace chrono_compute
