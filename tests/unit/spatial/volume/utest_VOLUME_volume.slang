// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/spatial/volume/Volume.slang"

void StoreAndLookup<T : IVolumeValue>(uint64_t volume, ArrayView<Vec3i> voxels, ArrayView<T> values,
                                       ArrayView<T> found, uint index)
{
    if (index >= uint(voxels.shape[0]))
        return;

    int3 voxel = voxels[index];
    VolumeStore<T>(volume, voxel.x, voxel.y, voxel.z, values[index]);
    found[index] = VolumeLookup<T>(volume, voxel.x, voxel.y, voxel.z);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void StoreAndLookupInts(uniform uint64_t volume, uniform ArrayView<Vec3i> voxels, uniform ArrayView<int32_t> values,
                        uniform ArrayView<int32_t> found, uint3 thread: SV_DispatchThreadID)
{
    StoreAndLookup(volume, voxels, values, found, thread.x);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void StoreAndLookupUnsigned(uniform uint64_t volume, uniform ArrayView<Vec3i> voxels,
                            uniform ArrayView<uint32_t> values, uniform ArrayView<uint32_t> found,
                            uint3 thread: SV_DispatchThreadID)
{
    StoreAndLookup(volume, voxels, values, found, thread.x);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void StoreAndLookupLongs(uniform uint64_t volume, uniform ArrayView<Vec3i> voxels, uniform ArrayView<int64_t> values,
                         uniform ArrayView<int64_t> found, uint3 thread: SV_DispatchThreadID)
{
    StoreAndLookup(volume, voxels, values, found, thread.x);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void StoreAndLookupFloats(uniform uint64_t volume, uniform ArrayView<Vec3i> voxels, uniform ArrayView<float> values,
                          uniform ArrayView<float> found, uint3 thread: SV_DispatchThreadID)
{
    StoreAndLookup(volume, voxels, values, found, thread.x);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void StoreAndLookupDoubles(uniform uint64_t volume, uniform ArrayView<Vec3i> voxels, uniform ArrayView<double> values,
                           uniform ArrayView<double> found, uint3 thread: SV_DispatchThreadID)
{
    StoreAndLookup(volume, voxels, values, found, thread.x);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void StoreAndLookupVec3(uniform uint64_t volume, uniform ArrayView<Vec3i> voxels, uniform ArrayView<Vec3> values,
                        uniform ArrayView<Vec3> found, uint3 thread: SV_DispatchThreadID)
{
    StoreAndLookup(volume, voxels, values, found, thread.x);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void StoreAndLookupVec3d(uniform uint64_t volume, uniform ArrayView<Vec3i> voxels, uniform ArrayView<Vec3d> values,
                         uniform ArrayView<Vec3d> found, uint3 thread: SV_DispatchThreadID)
{
    StoreAndLookup(volume, voxels, values, found, thread.x);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void StoreAndLookupVec4(uniform uint64_t volume, uniform ArrayView<Vec3i> voxels, uniform ArrayView<Vec4> values,
                        uniform ArrayView<Vec4> found, uint3 thread: SV_DispatchThreadID)
{
    StoreAndLookup(volume, voxels, values, found, thread.x);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void StoreAndLookupVec4d(uniform uint64_t volume, uniform ArrayView<Vec3i> voxels, uniform ArrayView<Vec4d> values,
                         uniform ArrayView<Vec4d> found, uint3 thread: SV_DispatchThreadID)
{
    StoreAndLookup(volume, voxels, values, found, thread.x);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void SampleFloats(uniform uint64_t volume,
                  uniform ArrayView<Vec3> points,
                  uniform int sampling_mode,
                  uniform ArrayView<float> values,
                  uniform ArrayView<Vec3> gradients,
                  uint3 thread: SV_DispatchThreadID)
{
    int index = int(thread.x);
    if (index >= points.shape[0])
        return;

    Vec3 gradient;
    float value = VolumeSampleGradF(volume, points[index], sampling_mode, gradient);
    values[index] = value == VolumeSampleF(volume, points[index], sampling_mode) ? value : -1.0e30f;
    gradients[index] = gradient;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void SampleVectors(uniform uint64_t volume,
                   uniform ArrayView<Vec3> points,
                   uniform ArrayView<Vec3> values,
                   uniform ArrayView<Mat33> gradients,
                   uint3 thread: SV_DispatchThreadID)
{
    int index = int(thread.x);
    if (index >= points.shape[0])
        return;

    Mat33 gradient;
    values[index] = VolumeSampleGrad<Vec3>(volume, points[index], volume_linear, gradient);
    gradients[index] = gradient;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void SampleIntsClosest(uniform uint64_t volume,
                       uniform ArrayView<Vec3> points,
                       uniform ArrayView<int32_t> values,
                       uint3 thread: SV_DispatchThreadID)
{
    int index = int(thread.x);
    if (index < points.shape[0])
        values[index] = VolumeSampleI(volume, points[index]);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void LookupIndices(uniform uint64_t volume,
                   uniform ArrayView<Vec3i> voxels,
                   uniform ArrayView<int32_t> indices,
                   uniform ArrayView<int32_t> voxel_count,
                   uint3 thread: SV_DispatchThreadID)
{
    int index = int(thread.x);
    if (index == 0)
        voxel_count[0] = VolumeVoxelCount(volume);
    if (index >= voxels.shape[0])
        return;

    int3 voxel = voxels[index];
    indices[index] = VolumeLookupIndex(volume, voxel.x, voxel.y, voxel.z);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void SampleIndexFloats(uniform uint64_t volume,
                       uniform ArrayView<Vec3> points,
                       uniform int sampling_mode,
                       uniform ArrayView<float> voxel_data,
                       uniform float background,
                       uniform ArrayView<float> values,
                       uniform ArrayView<Vec3> gradients,
                       uint3 thread: SV_DispatchThreadID)
{
    int index = int(thread.x);
    if (index >= points.shape[0])
        return;

    Vec3 gradient;
    values[index] = VolumeSampleGradIndex<float>(volume, points[index], sampling_mode, voxel_data, background, gradient);
    gradients[index] = gradient;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void TransformPoints(uniform uint64_t volume,
                     uniform ArrayView<Vec3> points,
                     uniform ArrayView<Vec3, 2> transformed,
                     uniform ArrayView<Vec3d, 2> widened,
                     uint3 thread: SV_DispatchThreadID)
{
    int index = int(thread.x);
    if (index >= points.shape[0])
        return;

    Vec3 point = points[index];
    transformed[index, 0] = VolumeIndexToWorld(volume, point);
    transformed[index, 1] = VolumeWorldToIndex(volume, point);
    transformed[index, 2] = VolumeIndexToWorldDir(volume, point);
    transformed[index, 3] = VolumeWorldToIndexDir(volume, point);
    widened[index, 0] = VolumeIndexToWorld(volume, Vec3d(point));
    widened[index, 1] = VolumeWorldToIndex(volume, Vec3d(point));
    widened[index, 2] = VolumeIndexToWorldDir(volume, Vec3d(point));
    widened[index, 3] = VolumeWorldToIndexDir(volume, Vec3d(point));
}
