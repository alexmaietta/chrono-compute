// SPDX-License-Identifier: BSD-3-Clause

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "chrono_compute/spatial/volume/Volume.h"
#include "support/DeviceTest.h"
#include "utest_VOLUME_volume_kernels.h"

using namespace chrono_compute;

namespace {

constexpr int32_t leaf_voxel_count = 512;
constexpr int32_t dense_width = 16;

const std::vector<Vec3i> two_tiles = {{0, 0, 0}, {8, 0, 8}};
const std::vector<Vec3i> stored_voxels = {{1, 2, 3}, {7, 7, 7}, {12, 3, 15}, {40, 0, 0}};

template <typename T>
std::vector<uint8_t> ListBytes(const std::vector<T>& values)
{
    std::vector<uint8_t> bytes(values.size() * sizeof(T));
    std::memcpy(bytes.data(), values.data(), bytes.size());
    return bytes;
}

std::vector<std::array<int32_t, 3>> SortVoxels(const std::vector<Vec3i>& voxels)
{
    std::vector<std::array<int32_t, 3>> sorted;
    for (const Vec3i& voxel : voxels)
        sorted.push_back({voxel.x, voxel.y, voxel.z});
    std::sort(sorted.begin(), sorted.end());
    return sorted;
}

float EvaluateRamp(int32_t i, int32_t j, int32_t k)
{
    return 0.5f + static_cast<float>(i) + 2.0f * static_cast<float>(j) +
           4.0f * static_cast<float>(k);
}

std::vector<float> ListRamp()
{
    std::vector<float> values;
    for (int32_t i = 0; i < dense_width; ++i)
        for (int32_t j = 0; j < dense_width; ++j)
            for (int32_t k = 0; k < dense_width; ++k)
                values.push_back(EvaluateRamp(i, j, k));
    return values;
}

class VOLUME_volume : public DeviceTest {
  protected:
    template <typename T, typename Parameters>
    static void ExpectStoredValues(
        const TypedKernel<Parameters>& kernel,
        const T& background,
        const std::vector<T>& values,
        const DataType& dtype
    )
    {
        const Volume volume = Volume::AllocateByTiles(
            Array<Vec3i>(two_tiles, GetStream()), VolumeTransform{}, background, GetStream()
        );
        const Array<T> found = Empty<T>({static_cast<int32_t>(values.size())}, GetDevice());
        Launch(
            kernel,
            {static_cast<uint32_t>(values.size()), 1, 1},
            {volume.GetId(),
             Array<Vec3i>(stored_voxels, GetStream()),
             Array<T>(values, GetStream()),
             found},
            GetStream()
        );

        std::vector<T> expected = values;
        expected.back() = background;
        EXPECT_EQ(ListBytes(found.List(GetStream())), ListBytes(expected));
        EXPECT_EQ(volume.GetDtype(), dtype);
        EXPECT_FALSE(volume.IsIndex());
    }

    static Volume MakeRampVolume(float background)
    {
        const Array<float, 3> ramp =
            Array<float, 3>(AnyArray(Array<float>(ListRamp(), GetStream()))
                                .Reshape({dense_width, dense_width, dense_width}));
        return Volume::FromDense(
            ramp, {0.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f}, background, GetStream()
        );
    }

    static std::pair<std::vector<float>, std::vector<Vec3>> SampleFloats(
        const Volume& volume,
        const std::vector<Vec3>& points,
        int32_t sampling_mode
    )
    {
        const int32_t count = static_cast<int32_t>(points.size());
        const Array<float> values = Empty<float>({count}, GetDevice());
        const Array<Vec3> gradients = Empty<Vec3>({count}, GetDevice());
        Launch(
            volume_test::SampleFloats,
            {static_cast<uint32_t>(count), 1, 1},
            {volume.GetId(), Array<Vec3>(points, GetStream()), sampling_mode, values, gradients},
            GetStream()
        );
        return {values.List(GetStream()), gradients.List(GetStream())};
    }

    static std::vector<int32_t> LookupIndices(
        const Volume& volume,
        const std::vector<Vec3i>& voxels
    )
    {
        const int32_t count = static_cast<int32_t>(voxels.size());
        const Array<int32_t> indices = Empty<int32_t>({count}, GetDevice());
        const Array<int32_t> voxel_count = Empty<int32_t>({1}, GetDevice());
        Launch(
            volume_test::LookupIndices,
            {static_cast<uint32_t>(count), 1, 1},
            {volume.GetId(), Array<Vec3i>(voxels, GetStream()), indices, voxel_count},
            GetStream()
        );
        std::vector<int32_t> found = indices.List(GetStream());
        found.push_back(voxel_count.List(GetStream())[0]);
        return found;
    }

    static std::vector<int32_t> CountUp(int64_t count)
    {
        std::vector<int32_t> values(static_cast<size_t>(count));
        for (size_t i = 0; i < values.size(); ++i)
            values[i] = static_cast<int32_t>(i);
        return values;
    }
};

}  // namespace

TEST_F(VOLUME_volume, stores_and_looks_up_every_value_type)
{
    ExpectStoredValues<int32_t>(
        volume_test::StoreAndLookupInts, -7, {1, -2, 3, 4}, dtype_for<int32_t>
    );
    ExpectStoredValues<uint32_t>(
        volume_test::StoreAndLookupUnsigned, 9u, {1u, 2u, 4000000000u, 4u}, dtype_for<uint32_t>
    );
    ExpectStoredValues<int64_t>(
        volume_test::StoreAndLookupLongs, -5, {1, -(int64_t{1} << 40), 3, 4}, dtype_for<int64_t>
    );
    ExpectStoredValues<float>(
        volume_test::StoreAndLookupFloats, 0.25f, {1.5f, -2.0f, 3.0f, 4.0f}, dtype_for<float>
    );
    ExpectStoredValues<double>(
        volume_test::StoreAndLookupDoubles, 0.125, {1.0 / 3.0, -2.0, 3.0, 4.0}, dtype_for<double>
    );
    ExpectStoredValues<Vec3>(
        volume_test::StoreAndLookupVec3,
        Vec3{-1.0f, -2.0f, -3.0f},
        {{1.0f, 2.0f, 3.0f}, {4.0f, 5.0f, 6.0f}, {7.0f, 8.0f, 9.0f}, {0.0f, 0.0f, 0.0f}},
        dtype_for<Vec3>
    );
    ExpectStoredValues<Vec3d>(
        volume_test::StoreAndLookupVec3d,
        Vec3d{-1.0, -2.0, -3.0},
        {{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}, {7.0, 8.0, 1.0 / 3.0}, {0.0, 0.0, 0.0}},
        dtype_for<Vec3d>
    );
    ExpectStoredValues<Vec4>(
        volume_test::StoreAndLookupVec4,
        Vec4{-1.0f, -2.0f, -3.0f, -4.0f},
        {{1.0f, 2.0f, 3.0f, 4.0f}, {5.0f, 6.0f, 7.0f, 8.0f}, {9.0f, 1.0f, 2.0f, 3.0f}, {}},
        dtype_for<Vec4>
    );
    ExpectStoredValues<Vec4d>(
        volume_test::StoreAndLookupVec4d,
        Vec4d{-1.0, -2.0, -3.0, -4.0},
        {{1.0, 2.0, 3.0, 4.0}, {5.0, 6.0, 7.0, 8.0}, {9.0, 1.0, 2.0, 1.0 / 3.0}, {}},
        dtype_for<Vec4d>
    );
}

TEST_F(VOLUME_volume, samples_a_ramp_linearly_with_its_gradient)
{
    constexpr float background = -1.0f;
    const Volume volume = MakeRampVolume(background);
    const std::vector<Vec3> points = {
        {1.25f, 2.5f, 3.75f}, {14.5f, 0.0f, 14.0f}, {-0.5f, 0.0f, 0.0f}
    };

    const auto [values, gradients] = SampleFloats(volume, points, Volume::linear);

    EXPECT_EQ(
        values,
        (std::vector<float>{21.75f, 71.0f, 0.5f * background + 0.5f * EvaluateRamp(0, 0, 0)})
    );
    EXPECT_EQ(
        ListBytes(std::vector<Vec3>(gradients.begin(), gradients.begin() + 2)),
        ListBytes(std::vector<Vec3>{{1.0f, 2.0f, 4.0f}, {1.0f, 2.0f, 4.0f}})
    );
    EXPECT_EQ(gradients[2].x, EvaluateRamp(0, 0, 0) - background);
}

TEST_F(VOLUME_volume, samples_the_closest_voxel_rounding_halves_away_from_zero)
{
    constexpr float background = -1.0f;
    const Volume volume = MakeRampVolume(background);
    const std::vector<Vec3> points = {
        {1.5f, 2.49f, 3.5f}, {-0.5f, 0.0f, 0.0f}, {-0.49f, 0.0f, 0.0f}
    };

    const auto [values, gradients] = SampleFloats(volume, points, Volume::closest);

    EXPECT_EQ(
        values, (std::vector<float>{EvaluateRamp(2, 2, 4), background, EvaluateRamp(0, 0, 0)})
    );
    EXPECT_EQ(
        ListBytes(gradients), ListBytes(std::vector<Vec3>(points.size(), Vec3{0.0f, 0.0f, 0.0f}))
    );
}

TEST_F(VOLUME_volume, samples_vector_grids_with_their_jacobian)
{
    std::vector<Vec3> field;
    for (int32_t i = 0; i < dense_width; ++i)
        for (int32_t j = 0; j < dense_width; ++j)
            for (int32_t k = 0; k < dense_width; ++k)
                field.push_back({static_cast<float>(i), 2.0f * j, 3.0f * k + i});
    const Array<Vec3, 3> dense = Array<Vec3, 3>(
        AnyArray(Array<Vec3>(field, GetStream())).Reshape({dense_width, dense_width, dense_width})
    );
    const Volume volume = Volume::FromDense(
        dense, {0.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f}, Vec3{0.0f, 0.0f, 0.0f}, GetStream()
    );

    const Array<Vec3> values = Empty<Vec3>({1}, GetDevice());
    const Array<Mat33> gradients = Empty<Mat33>({1}, GetDevice());
    const std::vector<Vec3> points = {{2.5f, 3.25f, 4.75f}};
    Launch(
        volume_test::SampleVectors,
        {1, 1, 1},
        {volume.GetId(), Array<Vec3>(points, GetStream()), values, gradients},
        GetStream()
    );

    EXPECT_EQ(
        ListBytes(values.List(GetStream())), ListBytes(std::vector<Vec3>{{2.5f, 6.5f, 16.75f}})
    );
    const Mat33 jacobian = {{{1.0f, 0.0f, 0.0f}, {0.0f, 2.0f, 0.0f}, {1.0f, 0.0f, 3.0f}}};
    EXPECT_EQ(ListBytes(gradients.List(GetStream())), ListBytes(std::vector<Mat33>{jacobian}));
}

TEST_F(VOLUME_volume, samples_integer_grids_at_the_closest_voxel)
{
    std::vector<int32_t> field(dense_width * dense_width * dense_width);
    for (size_t i = 0; i < field.size(); ++i)
        field[i] = static_cast<int32_t>(i);
    const Array<int32_t, 3> dense =
        Array<int32_t, 3>(AnyArray(Array<int32_t>(field, GetStream()))
                              .Reshape({dense_width, dense_width, dense_width}));
    const Volume volume =
        Volume::FromDense(dense, {0.0f, 0.0f, 0.0f}, {1.0f, 1.0f, 1.0f}, -3, GetStream());

    const std::vector<Vec3> points = {{1.5f, -0.4f, 2.2f}, {0.0f, -0.5f, 0.0f}};
    const Array<int32_t> values = Empty<int32_t>({2}, GetDevice());
    Launch(
        volume_test::SampleIntsClosest,
        {2, 1, 1},
        {volume.GetId(), Array<Vec3>(points, GetStream()), values},
        GetStream()
    );

    EXPECT_EQ(
        values.List(GetStream()), (std::vector<int32_t>{2 * dense_width * dense_width + 2, -3})
    );
}

TEST_F(VOLUME_volume, indexes_the_active_voxels_of_voxel_grids)
{
    const std::vector<Vec3i> points = {{5, 5, 5}, {0, 0, 0}, {100, -3, 7}, {5, 5, 5}, {6, 5, 5}};
    const Volume volume =
        Volume::AllocateByVoxels(Array<Vec3i>(points, GetStream()), VolumeTransform{}, GetStream());

    const std::vector<Vec3i> voxels = volume.GetVoxels(GetStream()).List(GetStream());
    std::vector<Vec3i> probes = voxels;
    probes.push_back({1, 0, 0});
    probes.push_back({1000, 0, 0});

    EXPECT_TRUE(volume.IsIndex());
    EXPECT_FALSE(volume.GetDtype().has_value());
    EXPECT_EQ(volume.GetVoxelCount(), 4);
    EXPECT_EQ(
        SortVoxels(voxels),
        (std::vector<std::array<int32_t, 3>>{{0, 0, 0}, {5, 5, 5}, {6, 5, 5}, {100, -3, 7}})
    );
    EXPECT_EQ(LookupIndices(volume, probes), (std::vector<int32_t>{0, 1, 2, 3, -1, -1, 4}));

    const VolumeActiveStats stats = volume.GetActiveStats(GetStream());
    EXPECT_EQ(stats.voxel_count, 4);
    EXPECT_EQ(stats.leaf_node_count, 2);
    EXPECT_EQ(stats.lower_node_count, 2);
    EXPECT_EQ(stats.upper_node_count, 2);
}

TEST_F(VOLUME_volume, samples_external_data_through_index_grids)
{
    constexpr float background = 7.0f;
    const std::vector<Vec3i> points = {{5, 5, 5}, {6, 5, 5}};
    const Volume volume =
        Volume::AllocateByVoxels(Array<Vec3i>(points, GetStream()), VolumeTransform{}, GetStream());
    const Array<float> voxel_data(std::vector<float>{10.0f, 30.0f}, GetStream());
    const auto sample = [&](const std::vector<Vec3>& probes, int32_t sampling_mode) {
        const int32_t count = static_cast<int32_t>(probes.size());
        const Array<float> values = Empty<float>({count}, GetDevice());
        const Array<Vec3> gradients = Empty<Vec3>({count}, GetDevice());
        Launch(
            volume_test::SampleIndexFloats,
            {static_cast<uint32_t>(count), 1, 1},
            {volume.GetId(),
             Array<Vec3>(probes, GetStream()),
             sampling_mode,
             voxel_data,
             background,
             values,
             gradients},
            GetStream()
        );
        return std::make_pair(values.List(GetStream()), gradients.List(GetStream()));
    };

    const auto [closest, closest_gradients] =
        sample({{5.0f, 5.0f, 5.0f}, {6.2f, 5.0f, 5.0f}, {5.0f, 6.0f, 5.0f}}, Volume::closest);
    const auto [linear, linear_gradients] = sample({{5.5f, 5.0f, 5.0f}}, Volume::linear);

    EXPECT_EQ(closest, (std::vector<float>{10.0f, 30.0f, background}));
    EXPECT_EQ(linear, (std::vector<float>{20.0f}));
    EXPECT_EQ(
        ListBytes(linear_gradients),
        ListBytes(std::vector<Vec3>{{20.0f, background - 20.0f, background - 20.0f}})
    );
}

TEST_F(VOLUME_volume, indexes_every_voxel_of_tile_index_grids)
{
    const Volume volume = Volume::AllocateByTiles(
        Array<Vec3i>(two_tiles, GetStream()), VolumeTransform{}, std::nullopt, GetStream()
    );

    std::vector<Vec3i> voxels = volume.GetVoxels(GetStream()).List(GetStream());
    std::vector<int32_t> expected = CountUp(volume.GetVoxelCount());
    expected.push_back(2 * leaf_voxel_count);

    EXPECT_TRUE(volume.IsIndex());
    EXPECT_EQ(volume.GetVoxelCount(), 2 * leaf_voxel_count);
    EXPECT_EQ(LookupIndices(volume, voxels), expected);
}

TEST_F(VOLUME_volume, transforms_between_index_and_world_space)
{
    const VolumeTransform transform =
        VolumeTransform::FromVoxelSize({0.5f, 2.0f, 4.0f}, {1.0f, -2.0f, 3.0f});
    const Volume volume =
        Volume::AllocateByTiles(Array<Vec3i>(two_tiles, GetStream()), transform, 0.0f, GetStream());
    const Array<Vec3, 2> transformed = Empty<Vec3, 2>({1, 4}, GetDevice());
    const Array<Vec3d, 2> widened = Empty<Vec3d, 2>({1, 4}, GetDevice());

    Launch(
        volume_test::TransformPoints,
        {1, 1, 1},
        {volume.GetId(),
         Array<Vec3>(std::vector<Vec3>{{1.0f, 2.0f, 3.0f}}, GetStream()),
         transformed,
         widened},
        GetStream()
    );

    EXPECT_EQ(
        ListBytes(transformed.List(GetStream())),
        ListBytes(
            std::vector<Vec3>{
                {1.5f, 2.0f, 15.0f}, {0.0f, 2.0f, 0.0f}, {0.5f, 4.0f, 12.0f}, {2.0f, 1.0f, 0.75f}
            }
        )
    );
    EXPECT_EQ(
        ListBytes(widened.List(GetStream())),
        ListBytes(
            std::vector<Vec3d>{
                {1.5, 2.0, 15.0}, {0.0, 2.0, 0.0}, {0.5, 4.0, 12.0}, {2.0, 1.0, 0.75}
            }
        )
    );
    EXPECT_EQ(
        ListBytes(std::vector<Vec3>{volume.GetVoxelSize()}),
        ListBytes(std::vector<Vec3>{{0.5f, 2.0f, 4.0f}})
    );
}

TEST_F(VOLUME_volume, writes_tiles_and_voxels_into_given_arrays)
{
    const Volume volume = Volume::AllocateByVoxels(
        Array<Vec3i>(stored_voxels, GetStream()), VolumeTransform{}, GetStream()
    );
    const Array<int32_t, 2> tile_rows = Zeros<int32_t, 2>({3, 3}, GetStream());
    const Array<Vec3i> voxels = Zeros<Vec3i>({4}, GetStream());

    volume.WriteTiles(tile_rows, GetStream());
    volume.WriteVoxels(voxels, GetStream());

    EXPECT_EQ(
        SortVoxels(Array<Vec3i>(AnyArray(tile_rows).View(dtype_for<Vec3i>)).List(GetStream())),
        (std::vector<std::array<int32_t, 3>>{{0, 0, 0}, {8, 0, 8}, {40, 0, 0}})
    );
    EXPECT_EQ(SortVoxels(voxels.List(GetStream())), SortVoxels(stored_voxels));
    EXPECT_THROW(volume.WriteVoxels(Zeros<Vec3i>({3}, GetStream()), GetStream()), ArgumentError);
}
