// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/array/GradArrayView.h"
#include "chrono_compute/spatial/volume/VolumeSampling.slang"

namespace chrono_compute {

interface ITrackedVolumeValue : IVolumeValue, IGradientElement
{
    associatedtype TrackedGradient : IDifferentiable;

    static TrackedGradient TrackGradient(Gradient gradient);
    static Differential FindVoxelSlope(
        VolumeCorner corner, Differential value_slope, TrackedGradient.Differential gradient_slope);
    static Vec3 FindPointSlope(
        VolumeCorner corner, This value, Differential value_slope, TrackedGradient.Differential gradient_slope);
}

Vec3 ApplyCornerCurvature(VolumeCorner corner, Vec3 direction)
{
    Vec3 signs = Vec3(corner.offset * 2 - 1);
    Vec3 weights = corner.axis_weights;
    float xy = signs.x * signs.y * weights.z;
    float xz = signs.x * signs.z * weights.y;
    float yz = signs.y * signs.z * weights.x;
    return Vec3(xy * direction.y + xz * direction.z,
                xy * direction.x + yz * direction.z,
                xz * direction.x + yz * direction.y);
}

#define CHRONO_COMPUTE_TRACKED_VOLUME_SCALAR(S) \
    extension S : ITrackedVolumeValue \
    { \
        typealias TrackedGradient = vector<S, 3>; \
        static TrackedGradient TrackGradient(vector<S, 3> gradient) { return gradient; } \
        static S FindVoxelSlope(VolumeCorner corner, S value_slope, vector<S, 3> gradient_slope) \
        { \
            return S(corner.weight) * value_slope + dot(vector<S, 3>(corner.weight_gradient), gradient_slope); \
        } \
        static Vec3 FindPointSlope(VolumeCorner corner, S value, S value_slope, vector<S, 3> gradient_slope) \
        { \
            return float(value * value_slope) * corner.weight_gradient \
                + ApplyCornerCurvature(corner, Vec3(value * gradient_slope)); \
        } \
    } \
    extension<let N : int> vector<S, N> : ITrackedVolumeValue \
    { \
        typealias TrackedGradient = matrix<S, N, 3>; \
        static TrackedGradient TrackGradient(matrix<S, N, 3> gradient) { return gradient; } \
        static vector<S, N> FindVoxelSlope( \
            VolumeCorner corner, vector<S, N> value_slope, matrix<S, N, 3> gradient_slope) \
        { \
            vector<S, N> slope; \
            for (int i = 0; i < N; ++i) \
                slope[i] = S.FindVoxelSlope(corner, value_slope[i], gradient_slope[i]); \
            return slope; \
        } \
        static Vec3 FindPointSlope( \
            VolumeCorner corner, vector<S, N> value, vector<S, N> value_slope, matrix<S, N, 3> gradient_slope) \
        { \
            Vec3 slope = Vec3(0.0f); \
            for (int i = 0; i < N; ++i) \
                slope += S.FindPointSlope(corner, value[i], value_slope[i], gradient_slope[i]); \
            return slope; \
        } \
    }

CHRONO_COMPUTE_TRACKED_VOLUME_SCALAR(float)
CHRONO_COMPUTE_TRACKED_VOLUME_SCALAR(double)

#undef CHRONO_COMPUTE_TRACKED_VOLUME_SCALAR

struct VolumeSampleSlopes<T : ITrackedVolumeValue> {
    T.Differential value;
    T.TrackedGradient.Differential gradient;
}

Vec3 FindValueSampleSlope<T : ITrackedVolumeValue>(
    uint64_t id, Vec3 uvw, int sampling_mode, VolumeSampleSlopes<T> slopes)
{
    VolumeValueAccessor<T> accessor = VolumeValueAccessor<T>(id);
    if (!accessor.IsValid() || sampling_mode != volume_linear)
        return Vec3(0.0f);

    Vec3 base = floor(uvw);
    Vec3 slope = Vec3(0.0f);
    for (int corner_index = 0; corner_index < volume_corner_count; ++corner_index)
    {
        VolumeCorner corner = VolumeCorner(corner_index, uvw - base);
        T value = accessor.ReadCached(int3(base) + corner.offset);
        slope += T.FindPointSlope(corner, value, slopes.value, slopes.gradient);
    }
    return slope;
}

struct IndexSampleSlopes<T : ITrackedVolumeValue> {
    Vec3 point;
    T.Differential background;
}

IndexSampleSlopes<T> AddIndexSampleSlopes<T : ITrackedVolumeValue>(uint64_t id, Vec3 uvw, int sampling_mode,
    GradArrayView<T> voxel_data, T background, VolumeSampleSlopes<T> slopes)
{
    IndexSampleSlopes<T> sample = {Vec3(0.0f), T.dzero()};
    bool is_linear = sampling_mode == volume_linear;
    if (!is_linear && sampling_mode != volume_closest)
        return sample;

    VolumeIndexAccessor<T> accessor = VolumeIndexAccessor<T>(id, voxel_data.values, background);
    Vec3 base = is_linear ? floor(uvw) : Vec3(RoundToVoxel(uvw));
    Vec3 fraction = is_linear ? uvw - base : Vec3(0.0f);
    int corner_count = is_linear ? volume_corner_count : 1;
    if (!is_linear)
        slopes.gradient = T.TrackedGradient.dzero();

    for (int corner_index = 0; corner_index < corner_count; ++corner_index)
    {
        VolumeCorner corner = VolumeCorner(corner_index, fraction);
        int position[1] = { accessor.FindVoxelCached(int3(base) + corner.offset) };
        if (is_linear)
            sample.point += T.FindPointSlope(corner, accessor.ReadVoxel(position[0]), slopes.value, slopes.gradient);

        T.Differential voxel_slope = T.FindVoxelSlope(corner, slopes.value, slopes.gradient);
        if (position[0] >= 0)
            voxel_data.AddGrad(position, voxel_slope);
        else
            sample.background = T.dadd(sample.background, voxel_slope);
    }
    return sample;
}

[BackwardDerivative(VolumeSampleBackward)]
[OverloadRank(1)]
T VolumeSample<T : ITrackedVolumeValue>(uint64_t id, Vec3 uvw, int sampling_mode)
{
    VolumeValueAccessor<T> accessor = VolumeValueAccessor<T>(id);
    return SampleVolume(accessor, uvw, sampling_mode);
}

void VolumeSampleBackward<T : ITrackedVolumeValue>(
    uint64_t id, inout DifferentialPair<Vec3> uvw, int sampling_mode, T.Differential slope)
{
    VolumeSampleSlopes<T> slopes = {slope, T.TrackedGradient.dzero()};
    uvw = diffPair(uvw.p, FindValueSampleSlope<T>(id, uvw.p, sampling_mode, slopes));
}

[BackwardDerivative(VolumeSampleGradBackward)]
[OverloadRank(1)]
T VolumeSampleGrad<T : ITrackedVolumeValue>(uint64_t id, Vec3 uvw, int sampling_mode, out T.TrackedGradient grad)
{
    VolumeValueAccessor<T> accessor = VolumeValueAccessor<T>(id);
    T.Gradient gradient;
    T value = SampleVolumeGradient(accessor, uvw, sampling_mode, gradient);
    grad = T.TrackGradient(gradient);
    return value;
}

void VolumeSampleGradBackward<T : ITrackedVolumeValue>(uint64_t id, inout DifferentialPair<Vec3> uvw,
    int sampling_mode, T.TrackedGradient.Differential grad, T.Differential slope)
{
    VolumeSampleSlopes<T> slopes = {slope, grad};
    uvw = diffPair(uvw.p, FindValueSampleSlope<T>(id, uvw.p, sampling_mode, slopes));
}

[BackwardDerivative(VolumeSampleIndexBackward)]
[OverloadRank(1)]
T VolumeSampleIndex<T : ITrackedVolumeValue>(
    uint64_t id, Vec3 uvw, int sampling_mode, GradArrayView<T> voxel_data, T background)
{
    VolumeIndexAccessor<T> accessor = VolumeIndexAccessor<T>(id, voxel_data.values, background);
    return SampleVolume(accessor, uvw, sampling_mode);
}

void VolumeSampleIndexBackward<T : ITrackedVolumeValue>(uint64_t id, inout DifferentialPair<Vec3> uvw,
    int sampling_mode, GradArrayView<T> voxel_data, inout DifferentialPair<T> background, T.Differential slope)
{
    VolumeSampleSlopes<T> slopes = {slope, T.TrackedGradient.dzero()};
    IndexSampleSlopes<T> sample =
        AddIndexSampleSlopes<T>(id, uvw.p, sampling_mode, voxel_data, background.p, slopes);
    uvw = diffPair(uvw.p, sample.point);
    background = diffPair(background.p, sample.background);
}

[BackwardDerivative(VolumeSampleGradIndexBackward)]
[OverloadRank(1)]
T VolumeSampleGradIndex<T : ITrackedVolumeValue>(uint64_t id, Vec3 uvw, int sampling_mode,
    GradArrayView<T> voxel_data, T background, out T.TrackedGradient grad)
{
    VolumeIndexAccessor<T> accessor = VolumeIndexAccessor<T>(id, voxel_data.values, background);
    T.Gradient gradient;
    T value = SampleVolumeGradient(accessor, uvw, sampling_mode, gradient);
    grad = T.TrackGradient(gradient);
    return value;
}

void VolumeSampleGradIndexBackward<T : ITrackedVolumeValue>(uint64_t id, inout DifferentialPair<Vec3> uvw,
    int sampling_mode, GradArrayView<T> voxel_data, inout DifferentialPair<T> background,
    T.TrackedGradient.Differential grad, T.Differential slope)
{
    VolumeSampleSlopes<T> slopes = {slope, grad};
    IndexSampleSlopes<T> sample =
        AddIndexSampleSlopes<T>(id, uvw.p, sampling_mode, voxel_data, background.p, slopes);
    uvw = diffPair(uvw.p, sample.point);
    background = diffPair(background.p, sample.background);
}

GradArrayView<T> TakeUntracked<T>(ArrayView<T> values)
{
    GradArrayView<T> untracked = {};
    untracked.values = values;
    return untracked;
}

[Differentiable]
[OverloadRank(1)]
T VolumeSampleIndex<T : ITrackedVolumeValue>(
    uint64_t id, Vec3 uvw, int sampling_mode, ArrayView<T> voxel_data, T background)
{
    return VolumeSampleIndex<T>(id, uvw, sampling_mode, TakeUntracked(voxel_data), background);
}

[Differentiable]
[OverloadRank(1)]
T VolumeSampleGradIndex<T : ITrackedVolumeValue>(uint64_t id, Vec3 uvw, int sampling_mode,
    ArrayView<T> voxel_data, T background, out T.TrackedGradient grad)
{
    return VolumeSampleGradIndex<T>(id, uvw, sampling_mode, TakeUntracked(voxel_data), background, grad);
}

}  // namespace chrono_compute
