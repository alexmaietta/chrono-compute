// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/math/random/Hash.slang"
#include "chrono_compute/math/random/Warps.slang"
#include "chrono_compute/runtime/types/Scalar.h"
#include "chrono_compute/runtime/types/Vector.h"

namespace chrono_compute {

struct NoiseLattice
{
    uint seed;
    int4 period;

    int4 Wrap(int4 cell)
    {
        [ForceUnroll]
        for (int axis = 0; axis < 4; ++axis)
            cell[axis] = period[axis] > 0 ? FloorMod(cell[axis], period[axis]) : cell[axis];
        return cell;
    }

    Vec4 PickSlope<let N : int>(int4 cell)
    {
        uint4 key = uint4(Wrap(cell));
        uint4 bits = HashPcg(uint4(key.xyz, CombineHashes(seed, key.w)));
        Vec2 pair = Vec2(MapBitsToUnit(bits.x), MapBitsToUnit(bits.y));
        if (N == 1)
            return Vec4(MapBitsToSignedUnit(bits.x), 0.0, 0.0, 0.0);
        if (N == 2)
            return Vec4(SampleUnitRing(pair.x), 0.0, 0.0);
        if (N == 3)
            return Vec4(SampleUnitSphereSurface(pair), 0.0);
        return normalize(Vec4(MapBitsToSignedUnit(bits.x),
                              MapBitsToSignedUnit(bits.y),
                              MapBitsToSignedUnit(bits.z),
                              MapBitsToSignedUnit(bits.w)));
    }
}

struct NoiseSample : IDifferentiable
{
    float value;
    Vec4 gradient;
}

[Differentiable]
Vec4 Fade(Vec4 t)
{
    return t * t * t * (t * (t * 6.0 - 15.0) + 10.0);
}

[Differentiable]
Vec4 FadeSlope(Vec4 t)
{
    return 30.0 * t * t * (t * (t - 2.0) + 1.0);
}

[Differentiable]
NoiseSample SampleLattice<let N : int>(no_diff NoiseLattice lattice, Vec4 position)
{
    Vec4 lower = no_diff floor(position);
    Vec4 offset = position - lower;
    Vec4 upper_weights = Fade(offset);
    Vec4 weight_slopes = FadeSlope(offset);

    float value = 0.0;
    Vec4 gradient = Vec4(0.0);
    [ForceUnroll]
    for (int corner = 0; corner < (1 << N); ++corner)
    {
        int4 side = (int4(corner) >> int4(0, 1, 2, 3)) & 1;
        Vec4 slope = no_diff lattice.PickSlope<N>(int4(lower) + side);
        Vec4 direction = no_diff Vec4(2 * side - 1);

        Vec4 weights = lerp(1.0 - upper_weights, upper_weights, no_diff Vec4(side));
        float height = dot(slope, offset - no_diff Vec4(side));
        float weight = weights.x * weights.y * weights.z * weights.w;
        Vec4 others = Vec4(weights.y * weights.z * weights.w,
                           weights.x * weights.z * weights.w,
                           weights.x * weights.y * weights.w,
                           weights.x * weights.y * weights.z);

        value += weight * height;
        gradient += weight * slope + height * (others * weight_slopes * direction);
    }
    return {value, gradient};
}

[ForwardDerivative(SampleNoiseForward)]
[BackwardDerivative(SampleNoiseBackward)]
float SampleNoise<let N : int>(no_diff NoiseLattice lattice, Vec4 position)
{
    return SampleLattice<N>(lattice, position).value;
}

[Differentiable]
DifferentialPair<float> SampleNoiseForward<let N : int>(no_diff NoiseLattice lattice, DifferentialPair<Vec4> position)
{
    NoiseSample sample = SampleLattice<N>(lattice, position.p);
    return diffPair(sample.value, dot(sample.gradient, position.d));
}

void SampleNoiseBackward<let N : int>(NoiseLattice lattice, inout DifferentialPair<Vec4> position, float slope)
{
    position = diffPair(position.p, slope * SampleLattice<N>(lattice, position.p).gradient);
}

[Differentiable]
float Noise(no_diff uint seed, float x)
{
    return SampleNoise<1>({seed, int4(0)}, Vec4(x, 0.0, 0.0, 0.0));
}

[Differentiable]
float Noise(no_diff uint seed, Vec2 xy)
{
    return SampleNoise<2>({seed, int4(0)}, Vec4(xy, 0.0, 0.0));
}

[Differentiable]
float Noise(no_diff uint seed, Vec3 xyz)
{
    return SampleNoise<3>({seed, int4(0)}, Vec4(xyz, 0.0));
}

[Differentiable]
float Noise(no_diff uint seed, Vec4 xyzt)
{
    return SampleNoise<4>({seed, int4(0)}, xyzt);
}

[Differentiable]
float Pnoise(no_diff uint seed, float x, no_diff int px)
{
    return SampleNoise<1>({seed, int4(px, 0, 0, 0)}, Vec4(x, 0.0, 0.0, 0.0));
}

[Differentiable]
float Pnoise(no_diff uint seed, Vec2 xy, no_diff int px, no_diff int py)
{
    return SampleNoise<2>({seed, int4(px, py, 0, 0)}, Vec4(xy, 0.0, 0.0));
}

[Differentiable]
float Pnoise(no_diff uint seed, Vec3 xyz, no_diff int px, no_diff int py, no_diff int pz)
{
    return SampleNoise<3>({seed, int4(px, py, pz, 0)}, Vec4(xyz, 0.0));
}

[Differentiable]
float Pnoise(no_diff uint seed, Vec4 xyzt, no_diff int px, no_diff int py, no_diff int pz, no_diff int pt)
{
    return SampleNoise<4>({seed, int4(px, py, pz, pt)}, xyzt);
}

struct NoiseOctaves
{
    uint count = 1u;
    float lacunarity = 2.0;
    float gain = 0.5;
}

[Differentiable]
Vec4 AccumulateOctaves<let N : int>(no_diff uint seed, Vec4 position, no_diff NoiseOctaves octaves)
{
    static const uint max_octave_count = 16u;
    Vec4 sum = Vec4(0.0);
    float frequency = 1.0;
    float amplitude = 1.0;
    [MaxIters(max_octave_count)]
    for (uint octave = 0u; octave < min(octaves.count, max_octave_count); ++octave)
    {
        sum += amplitude * SampleLattice<N>({seed, int4(0)}, frequency * position).gradient;
        frequency = frequency * octaves.lacunarity;
        amplitude = amplitude * octaves.gain;
    }
    return sum;
}

[ForwardDerivative(SumOctaveGradientsForward)]
[BackwardDerivative(SumOctaveGradientsBackward)]
Vec4 SumOctaveGradients<let N : int>(no_diff uint seed, Vec4 position, no_diff NoiseOctaves octaves)
{
    return AccumulateOctaves<N>(seed, position, octaves);
}

[Differentiable]
DifferentialPair<Vec4> SumOctaveGradientsForward<let N : int>(no_diff uint seed,
                                                             DifferentialPair<Vec4> position,
                                                             no_diff NoiseOctaves octaves)
{
    return fwd_diff(AccumulateOctaves<N>)(seed, position, octaves);
}

void SumOctaveGradientsBackward<let N : int>(uint seed,
                                             inout DifferentialPair<Vec4> position,
                                             NoiseOctaves octaves,
                                             Vec4 slope)
{
    DifferentialPair<Vec4> along_slope = diffPair(position.p, slope);
    position = diffPair(position.p, fwd_diff(AccumulateOctaves<N>)(seed, along_slope, octaves).d);
}

[Differentiable]
Vec3 CurlPotentials<let N : int>(no_diff uint seed, Vec4 position, no_diff NoiseOctaves octaves)
{
    Vec3 first = SumOctaveGradients<N>(no_diff CombineHashes(seed, 1u), position, octaves).xyz;
    Vec3 second = SumOctaveGradients<N>(no_diff CombineHashes(seed, 2u), position, octaves).xyz;
    Vec3 third = SumOctaveGradients<N>(no_diff CombineHashes(seed, 3u), position, octaves).xyz;
    return Vec3(third.y - second.z, first.z - third.x, second.x - first.y);
}

[Differentiable]
Vec2 Curlnoise(no_diff uint seed, Vec2 xy, no_diff NoiseOctaves octaves = NoiseOctaves())
{
    Vec4 slope = SumOctaveGradients<2>(seed, Vec4(xy, 0.0, 0.0), octaves);
    return Vec2(-slope.y, slope.x);
}

[Differentiable]
Vec3 Curlnoise(no_diff uint seed, Vec3 xyz, no_diff NoiseOctaves octaves = NoiseOctaves())
{
    return CurlPotentials<3>(seed, Vec4(xyz, 0.0), octaves);
}

[Differentiable]
Vec3 Curlnoise(no_diff uint seed, Vec4 xyzt, no_diff NoiseOctaves octaves = NoiseOctaves())
{
    return CurlPotentials<4>(seed, xyzt, octaves);
}

}  // namespace chrono_compute
