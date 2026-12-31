// SPDX-License-Identifier: BSD-3-Clause

#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/autodiff/GradCheck.h"
#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/array/tape/Tape.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/module/Launch.h"
#include "chrono_compute/runtime/module/Module.h"
#include "chrono_compute/spatial/volume/Volume.h"
#include "support/DeviceTest.h"

using namespace chrono_compute;

namespace {

using VOLUME_gradients = DeviceTest;

constexpr const char* source = R"slang(
#include "chrono_compute/spatial/volume/Volume.slang"

[Differentiable]
[shader("compute")]
[numthreads(1, 1, 1)]
void SampleFloats(uniform uint64_t volume,
                  uniform GradArrayView<Vec3> points,
                  uniform GradArrayView<float> values,
                  uniform GradArrayView<Vec3> slopes)
{
    Vec3 slope;
    values[0] = VolumeSampleF(volume, points[0], volume_linear);
    values[1] = VolumeSampleGradF(volume, points[1], volume_linear, slope);
    values[2] = VolumeSampleF(volume, points[1], volume_closest) * points[0].x;
    values[3] = VolumeSample<float>(volume, points[1], volume_linear);
    slopes[0] = slope;
}

[Differentiable]
[shader("compute")]
[numthreads(1, 1, 1)]
void SampleVectors(uniform uint64_t volume,
                   uniform GradArrayView<Vec3> points,
                   uniform GradArrayView<Vec3> values,
                   uniform GradArrayView<Mat33> slopes)
{
    Mat33 slope;
    values[0] = VolumeSampleV(volume, points[0], volume_linear);
    values[1] = VolumeSampleGrad<Vec3>(volume, points[1], volume_linear, slope);
    slopes[0] = slope;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void StoreDoubles(uniform uint64_t volume, uniform ArrayView<double> values, uint3 thread: SV_DispatchThreadID)
{
    static const int width = 4;
    int i = int(thread.x);
    VolumeStore<double>(volume, i / (width * width), i / width % width, i % width, values[i]);
}

[Differentiable]
[shader("compute")]
[numthreads(1, 1, 1)]
void SampleDoubles(uniform uint64_t volume,
                   uniform GradArrayView<Vec3> points,
                   uniform GradArrayView<double> values,
                   uniform GradArrayView<Vec3d> slopes)
{
    Vec3d slope;
    values[0] = VolumeSample<double>(volume, points[0], volume_linear);
    values[1] = VolumeSampleGrad<double>(volume, points[1], volume_linear, slope);
    slopes[0] = slope;
}

[Differentiable]
[shader("compute")]
[numthreads(1, 1, 1)]
void SampleIndexed(uniform uint64_t volume,
                   uniform GradArrayView<Vec3> points,
                   uniform GradArrayView<float> voxels,
                   uniform GradArrayView<float> background,
                   uniform GradArrayView<float> values,
                   uniform GradArrayView<Vec3> slopes)
{
    Vec3 slope;
    float outside = background[0];
    [MaxIters(2)]
    for (int sampling_mode = volume_closest; sampling_mode <= volume_linear; ++sampling_mode)
        values[sampling_mode] = VolumeSampleIndex<float>(volume, points[0], sampling_mode, voxels, outside);
    values[2] = VolumeSampleGradIndex<float>(volume, points[1], volume_linear, voxels, outside, slope);
    slopes[0] = slope;
}

[Differentiable]
[shader("compute")]
[numthreads(1, 1, 1)]
void SampleUntrackedVoxels(uniform uint64_t volume,
                           uniform ArrayView<float> voxels,
                           uniform GradArrayView<Vec3> points,
                           uniform GradArrayView<float> values)
{
    values[0] = VolumeSampleIndex<float>(volume, points[0], volume_linear, voxels, 0.0f);
}

[Differentiable]
[shader("compute")]
[numthreads(1, 1, 1)]
void TransformPoints(uniform uint64_t volume,
                     uniform GradArrayView<Vec3> points,
                     uniform GradArrayView<Vec3> transformed,
                     uniform GradArrayView<Vec3d> widened)
{
    transformed[0] = VolumeIndexToWorld(volume, points[0]);
    transformed[1] = VolumeWorldToIndex(volume, points[0]);
    transformed[2] = VolumeIndexToWorldDir(volume, points[1]);
    transformed[3] = VolumeWorldToIndexDir(volume, points[1]);
    widened[0] = VolumeIndexToWorld(volume, Vec3d(points[0]));
    widened[1] = VolumeWorldToIndex(volume, Vec3d(points[0]));
    widened[2] = VolumeIndexToWorldDir(volume, Vec3d(points[1]));
    widened[3] = VolumeWorldToIndexDir(volume, Vec3d(points[1]));
}
)slang";

struct OutputShape {
    int32_t count;
    DataType dtype;
};

constexpr int32_t dense_width = 4;
constexpr int32_t dense_voxel_count = dense_width * dense_width * dense_width;

const std::vector<Vec3> sample_points = {{1.3f, 0.6f, 1.2f}, {0.7f, 1.4f, 1.6f}};

float DrawValue(int32_t index)
{
    constexpr int32_t value_count = 7;
    return static_cast<float>(index * index % value_count) - 0.4f * static_cast<float>(value_count);
}

Kernel GetKernel(const char* name)
{
    static const Module module(source);
    return module.GetKernel(name);
}

void CheckKernel(
    const char* kernel,
    const Volume& volume,
    const std::vector<AnyArray>& inputs,
    const std::vector<OutputShape>& output_shapes,
    const Stream& stream
)
{
    const auto run = [&](const std::vector<AnyArray>& tracked) {
        std::vector<KernelArgument> arguments = {volume};
        arguments.insert(arguments.end(), tracked.begin(), tracked.end());

        std::vector<AnyArray> outputs;
        for (const OutputShape& shape : output_shapes)
        {
            outputs.push_back(Zeros({shape.count}, shape.dtype, stream).WithGrad(stream));
            arguments.push_back(outputs.back());
        }
        Launch(GetKernel(kernel), {1, 1, 1}, arguments, stream);
        return outputs;
    };
    autodiff::GradCheck(run, inputs, stream);
}

template <typename T>
Volume BuildDenseVolume(const std::vector<T>& values, const Stream& stream)
{
    const AnyArray dense =
        AnyArray(Array<T>(values, stream)).Reshape({dense_width, dense_width, dense_width});
    return Volume::FromDense(dense, {0.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f}, T{}, stream);
}

template <typename T>
AnyArray Track(const std::vector<T>& values, const Stream& stream)
{
    return Array<T>(values, stream).WithGrad(stream);
}

}  // namespace

TEST_F(VOLUME_gradients, follow_float_samples_and_their_slopes)
{
    std::vector<float> values;
    for (int32_t voxel = 0; voxel < dense_voxel_count; ++voxel)
        values.push_back(DrawValue(voxel));

    CheckKernel(
        "SampleFloats",
        BuildDenseVolume(values, GetStream()),
        {Track(sample_points, GetStream())},
        {{4, dtype_for<float>}, {1, dtype_for<Vec3>}},
        GetStream()
    );
}

TEST_F(VOLUME_gradients, follow_vector_samples_and_their_slopes)
{
    std::vector<Vec3> values;
    for (int32_t voxel = 0; voxel < dense_voxel_count; ++voxel)
        values.push_back({DrawValue(voxel), DrawValue(voxel + 1), DrawValue(2 * voxel)});

    CheckKernel(
        "SampleVectors",
        BuildDenseVolume(values, GetStream()),
        {Track(sample_points, GetStream())},
        {{2, dtype_for<Vec3>}, {1, dtype_for<Mat33>}},
        GetStream()
    );
}

TEST_F(VOLUME_gradients, follow_double_samples_and_their_slopes)
{
    std::vector<double> values;
    for (int32_t voxel = 0; voxel < dense_voxel_count; ++voxel)
        values.push_back(DrawValue(voxel));

    const Volume volume = Volume::AllocateByTiles(
        Array<Vec3i>(std::vector<Vec3i>{{0, 0, 0}}, GetStream()),
        VolumeTransform{},
        0.0,
        GetStream()
    );
    Launch(
        GetKernel("StoreDoubles"),
        {1, 1, 1},
        {volume, Array<double>(values, GetStream())},
        GetStream()
    );

    CheckKernel(
        "SampleDoubles",
        volume,
        {Track(sample_points, GetStream())},
        {{2, dtype_for<double>}, {1, dtype_for<Vec3d>}},
        GetStream()
    );
}

TEST_F(VOLUME_gradients, reach_voxel_values_and_the_background_of_index_volumes)
{
    const std::vector<Vec3i> voxels = {{1, 0, 1}, {1, 1, 1}, {2, 1, 1}, {0, 1, 1}, {1, 2, 2}};
    const Volume volume =
        Volume::AllocateByVoxels(Array<Vec3i>(voxels, GetStream()), VolumeTransform{}, GetStream());

    std::vector<float> values;
    for (int32_t voxel = 0; voxel < static_cast<int32_t>(voxels.size()); ++voxel)
        values.push_back(DrawValue(voxel));

    CheckKernel(
        "SampleIndexed",
        volume,
        {Track(sample_points, GetStream()),
         Track(values, GetStream()),
         Track(std::vector<float>{0.75f}, GetStream())},
        {{3, dtype_for<float>}, {1, dtype_for<Vec3>}},
        GetStream()
    );
    CheckKernel(
        "SampleUntrackedVoxels",
        volume,
        {Array<float>(values, GetStream()), Track(sample_points, GetStream())},
        {{1, dtype_for<float>}},
        GetStream()
    );
}

TEST_F(VOLUME_gradients, follow_points_between_index_and_world_space)
{
    const VolumeTransform sheared = {
        {{{0.5f, 0.1f, 0.0f}, {0.0f, 0.4f, 0.2f}, {0.1f, 0.0f, 0.8f}}}, {1.0f, -2.0f, 0.5f}
    };
    const Volume volume = Volume::AllocateByVoxels(
        Array<Vec3i>(std::vector<Vec3i>{{0, 0, 0}}, GetStream()), sheared, GetStream()
    );

    CheckKernel(
        "TransformPoints",
        volume,
        {Track(sample_points, GetStream())},
        {{4, dtype_for<Vec3>}, {4, dtype_for<Vec3d>}},
        GetStream()
    );
}

TEST_F(VOLUME_gradients, refuse_to_be_lost_in_a_dense_volume)
{
    const std::vector<float> values(static_cast<size_t>(dense_voxel_count), 1.0f);
    const AnyArray dense =
        Track(values, GetStream()).Reshape({dense_width, dense_width, dense_width});
    const auto build = [](const AnyArray& voxels) {
        return Volume::FromDense(voxels, {0.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f}, 0.0f, GetStream());
    };
    Tape tape;
    const ScopedTape recording(tape);

    EXPECT_THROW(build(dense), ArgumentError);
    EXPECT_NO_THROW(build(dense.Detach()));
}
