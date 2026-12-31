// SPDX-License-Identifier: BSD-3-Clause

#include <algorithm>
#include <array>
#include <cstdint>
#include <filesystem>
#include <optional>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Capture.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/spatial/volume/Volume.h"
#include "support/DeviceTest.h"
#include "support/TemporaryFile.h"

using namespace chrono_compute;

namespace {

constexpr int32_t leaf_voxel_count = 512;

const std::vector<Vec3i> two_tiles = {{0, 0, 0}, {8, 0, 8}};
const std::vector<Vec3i> three_tiles = {{0, 0, 0}, {9, 1, 2}, {-1, 20, 3}};
const std::vector<Vec3i> five_tiles = {{0, 0, 0}, {8, 0, 0}, {16, 0, 0}, {0, 8, 0}, {200, 0, 0}};
const VolumeTileCapacity eight_tiles = {8, std::nullopt, std::nullopt};

std::vector<std::array<int32_t, 3>> SortVoxels(const std::vector<Vec3i>& voxels)
{
    std::vector<std::array<int32_t, 3>> sorted;
    for (const Vec3i& voxel : voxels)
        sorted.push_back({voxel.x, voxel.y, voxel.z});
    std::sort(sorted.begin(), sorted.end());
    return sorted;
}

class VOLUME_allocation : public DeviceTest {
  protected:
    static Volume AllocateTiles(
        const std::vector<Vec3i>& points,
        const VolumeTileCapacity& capacity,
        const VolumePointOptions& options = {}
    )
    {
        return Volume::AllocateByTiles(
            Array<Vec3i>(points, GetStream()),
            VolumeTransform{},
            1.5f,
            GetStream(),
            capacity,
            options
        );
    }

    static Volume AllocateVoxels(
        const std::vector<Vec3i>& points,
        const VolumeVoxelCapacity& capacity,
        const VolumePointOptions& options = {}
    )
    {
        return Volume::AllocateByVoxels(
            Array<Vec3i>(points, GetStream()), VolumeTransform{}, GetStream(), capacity, options
        );
    }

    static std::vector<std::array<int32_t, 3>> ListActiveTiles(const Volume& volume)
    {
        const int32_t active = volume.GetActiveStats(GetStream()).leaf_node_count;
        std::vector<Vec3i> tiles = volume.GetTiles(GetStream()).List(GetStream());
        tiles.resize(static_cast<size_t>(active));
        return SortVoxels(tiles);
    }

    static std::vector<uint8_t> ListBytes(const Volume& volume)
    {
        return volume.GetArray().List(GetStream());
    }

    static uint32_t ReadStatus(const Array<uint32_t>& status)
    {
        return status.List(GetStream())[0];
    }
};

}  // namespace

TEST_F(VOLUME_allocation, allocates_the_tiles_holding_index_and_world_points)
{
    const std::vector<Vec3i> index_points = {{0, 0, 0}, {9, 1, 2}, {-1, 20, 3}, {9, 1, 2}};
    const std::vector<Vec3> world_points = {
        {4.25f, 0.0f, 0.0f}, {-0.25f, 0.0f, 0.0f}, {-0.3f, 0.0f, 0.0f}
    };
    const VolumeTransform half_voxels =
        VolumeTransform::FromVoxelSize({0.5f, 0.5f, 0.5f}, {0.0f, 0.0f, 0.0f});

    const Volume by_index = Volume::AllocateByTiles(
        Array<Vec3i>(index_points, GetStream()), VolumeTransform{}, 0.0f, GetStream()
    );
    const Volume by_world = Volume::AllocateByTiles(
        Array<Vec3>(world_points, GetStream()), half_voxels, 0.0f, GetStream()
    );

    EXPECT_EQ(by_index.GetTileCount(), 3);
    EXPECT_EQ(by_index.GetVoxelCount(), 3 * leaf_voxel_count);
    EXPECT_EQ(
        SortVoxels(by_index.GetTiles(GetStream()).List(GetStream())),
        (std::vector<std::array<int32_t, 3>>{{-8, 16, 0}, {0, 0, 0}, {8, 0, 0}})
    );
    EXPECT_EQ(
        SortVoxels(by_world.GetTiles(GetStream()).List(GetStream())),
        (std::vector<std::array<int32_t, 3>>{{-8, 0, 0}, {0, 0, 0}, {8, 0, 0}})
    );
}

TEST_F(VOLUME_allocation, allocates_boxes_given_in_index_or_world_space)
{
    const Volume by_index = Volume::Allocate(
        Vec3i{-9, 0, 0}, Vec3i{8, 7, 7}, {0.5f, 0.5f, 0.5f}, 0.0f, {0.0f, 0.0f, 0.0f}, GetStream()
    );
    const Volume by_world = Volume::Allocate(
        Vec3{-3.5f, 1.0f, 1.0f},
        Vec3{5.0f, 4.5f, 4.5f},
        {0.5f, 0.5f, 0.5f},
        0.0f,
        {1.0f, 1.0f, 1.0f},
        GetStream()
    );

    const std::vector<std::array<int32_t, 3>> tiles = {
        {-16, 0, 0}, {-8, 0, 0}, {0, 0, 0}, {8, 0, 0}
    };
    EXPECT_EQ(SortVoxels(by_index.GetTiles(GetStream()).List(GetStream())), tiles);
    EXPECT_EQ(SortVoxels(by_world.GetTiles(GetStream()).List(GetStream())), tiles);
}

TEST_F(VOLUME_allocation, builds_the_same_bytes_from_any_point_order)
{
    std::vector<Vec3i> points;
    for (int32_t i = 0; i < 1024; ++i)
        points.push_back({(i * 37) % 300 - 150, (i * 11) % 90, -(i * 5) % 70});
    std::vector<Vec3i> reversed(points.rbegin(), points.rend());
    reversed.push_back(points.front());

    const auto list_bytes = [](const Volume& volume) {
        return volume.GetArray().List(GetStream());
    };
    const auto build_voxels = [&](const std::vector<Vec3i>& order) {
        return list_bytes(
            Volume::AllocateByVoxels(
                Array<Vec3i>(order, GetStream()), VolumeTransform{}, GetStream()
            )
        );
    };
    const auto build_tiles = [&](const std::vector<Vec3i>& order,
                                 const std::optional<VolumeValue>& background) {
        return list_bytes(
            Volume::AllocateByTiles(
                Array<Vec3i>(order, GetStream()), VolumeTransform{}, background, GetStream()
            )
        );
    };

    EXPECT_EQ(build_voxels(points), build_voxels(reversed));
    EXPECT_EQ(build_tiles(points, std::nullopt), build_tiles(reversed, std::nullopt));
    EXPECT_EQ(build_tiles(points, 2.5f), build_tiles(reversed, 2.5f));
}

TEST_F(VOLUME_allocation, rejects_empty_points_singular_transforms_and_foreign_bytes)
{
    VolumeTransform flat;
    flat.matrix.rows[2].z = 0.0f;

    EXPECT_THROW(
        Volume::AllocateByVoxels(Empty<Vec3i>({0}, GetDevice()), VolumeTransform{}, GetStream()),
        ArgumentError
    );
    EXPECT_THROW(
        Volume::AllocateByVoxels(Array<Vec3i>(two_tiles, GetStream()), flat, GetStream()),
        ArgumentError
    );
    EXPECT_THROW(Volume(Zeros<uint8_t>({1024}, GetStream()), GetStream()), ArgumentError);
    EXPECT_THROW(
        VolumeTransform::FromVoxelSize({1.0f, -1.0f, 1.0f}, {0.0f, 0.0f, 0.0f}), ArgumentError
    );
}

TEST_F(VOLUME_allocation, reserves_capacity_and_reports_the_active_topology)
{
    const Volume volume = AllocateTiles(three_tiles, eight_tiles);
    const VolumeRebuildInfo info = volume.GetRebuildInfo();
    const VolumeActiveStats stats = volume.GetActiveStats(GetStream());

    EXPECT_TRUE(volume.IsRebuildable());
    EXPECT_EQ(info.kind, "tiles");
    EXPECT_EQ(info.max_voxel_count, 8u * leaf_voxel_count);
    EXPECT_EQ(info.max_leaf_node_count, 8u);
    EXPECT_EQ(info.max_lower_node_count, 8u);
    EXPECT_EQ(info.max_upper_node_count, 8u);
    EXPECT_EQ(volume.GetTileCount(), 8);
    EXPECT_EQ(stats.leaf_node_count, 3);
    EXPECT_EQ(stats.voxel_count, 3 * leaf_voxel_count);
    EXPECT_EQ(ListActiveTiles(volume), SortVoxels({{-8, 16, 0}, {0, 0, 0}, {8, 0, 0}}));

    const VolumeRebuildInfo fixed = AllocateTiles(two_tiles, eight_tiles).GetRebuildInfo();
    const Volume exact = Volume::AllocateByTiles(
        Array<Vec3i>(two_tiles, GetStream()), VolumeTransform{}, 1.5f, GetStream()
    );
    EXPECT_FALSE(exact.IsRebuildable());
    EXPECT_FALSE(exact.GetRebuildInfo().kind.has_value());
    EXPECT_EQ(fixed.max_leaf_node_count, 8u);
}

TEST_F(VOLUME_allocation, rebuilds_to_the_bytes_of_a_fresh_allocation)
{
    Volume tiles = AllocateTiles(three_tiles, eight_tiles);
    const uint64_t id = tiles.GetId();

    tiles.Rebuild(Array<Vec3i>(five_tiles, GetStream()), GetStream());
    EXPECT_EQ(ListActiveTiles(tiles), SortVoxels(five_tiles));
    EXPECT_EQ(ListBytes(tiles), ListBytes(AllocateTiles(five_tiles, eight_tiles)));

    tiles.Rebuild(Array<Vec3i>(two_tiles, GetStream()), GetStream());
    EXPECT_EQ(ListActiveTiles(tiles), SortVoxels(two_tiles));
    EXPECT_EQ(ListBytes(tiles), ListBytes(AllocateTiles(two_tiles, eight_tiles)));
    EXPECT_EQ(tiles.GetId(), id);

    const VolumeVoxelCapacity six_voxels = {6, std::nullopt, std::nullopt, std::nullopt};
    const std::vector<Vec3i> moved = {{1, 2, 3}, {300, 0, 0}, {1, 2, 4}};
    Volume voxels = AllocateVoxels({{0, 0, 0}, {5, 5, 5}}, six_voxels);
    voxels.Rebuild(Array<Vec3i>(moved, GetStream()), GetStream());

    EXPECT_EQ(voxels.GetRebuildInfo().kind, "voxels");
    EXPECT_EQ(voxels.GetActiveStats(GetStream()).voxel_count, 3);
    EXPECT_EQ(ListBytes(voxels), ListBytes(AllocateVoxels(moved, six_voxels)));
}

TEST_F(VOLUME_allocation, reports_exceeded_capacities_and_skips_masked_points)
{
    const Array<uint32_t> status = Zeros<uint32_t>({1}, GetStream());
    const std::vector<Vec3i> far_tiles = {{0, 0, 0}, {128, 0, 0}, {256, 0, 0}};

    const Volume few_tiles =
        AllocateTiles(five_tiles, {2, std::nullopt, std::nullopt}, {{}, status});
    EXPECT_EQ(ReadStatus(status), Volume::rebuild_leaf_capacity_exceeded);
    EXPECT_EQ(few_tiles.GetActiveStats(GetStream()).leaf_node_count, 2);

    AllocateTiles(far_tiles, {3, 1, std::nullopt}, {{}, status});
    EXPECT_EQ(ReadStatus(status), Volume::rebuild_lower_capacity_exceeded);

    AllocateVoxels(three_tiles, {2, 3, std::nullopt, std::nullopt}, {{}, status});
    EXPECT_EQ(ReadStatus(status), Volume::rebuild_voxel_capacity_exceeded);

    const Array<int32_t> mask(std::vector<int32_t>{1, 0, 0, 1, 0}, GetStream());
    Volume masked = AllocateTiles(five_tiles, eight_tiles, {mask, status});
    EXPECT_EQ(ReadStatus(status), Volume::rebuild_success);
    EXPECT_EQ(ListActiveTiles(masked), SortVoxels({{0, 0, 0}, {0, 8, 0}}));

    masked.Rebuild(Empty<Vec3i>({0}, GetDevice()), GetStream(), {std::nullopt, status});
    EXPECT_EQ(ReadStatus(status), Volume::rebuild_invalid_input);
    EXPECT_EQ(masked.GetActiveStats(GetStream()).leaf_node_count, 2);
}

TEST_F(VOLUME_allocation, replays_a_captured_rebuild_like_an_eager_one)
{
    Volume captured = AllocateTiles(two_tiles, eight_tiles);
    Array<Vec3i> points(three_tiles, GetStream());

    CaptureBegin(GetStream());
    captured.Rebuild(points, GetStream());
    const Graph graph = CaptureEnd(GetStream());

    points.Assign({{40, 0, 0}, {0, -9, 0}, {40, 1, 1}}, GetStream());
    CaptureLaunch(graph, GetStream());

    Volume eager = AllocateTiles(two_tiles, eight_tiles);
    eager.Rebuild(points, GetStream());
    EXPECT_EQ(ListBytes(captured), ListBytes(eager));
    EXPECT_EQ(ListActiveTiles(captured), SortVoxels({{0, -16, 0}, {40, 0, 0}}));
}

TEST_F(VOLUME_allocation, saves_rebuilt_volumes_as_valid_grids)
{
    Volume volume = AllocateTiles(three_tiles, eight_tiles);
    volume.Rebuild(Array<Vec3i>(five_tiles, GetStream()), GetStream());

    const TemporaryFile file(".nvdb");
    const std::filesystem::path& path = file.GetPath();
    volume.SaveToNvdb(path, VolumeCodec::None, GetStream());
    const Volume loaded = Volume::LoadFromNvdb(path, GetStream());

    EXPECT_FALSE(loaded.IsRebuildable());
    EXPECT_EQ(loaded.GetTileCount(), 5);
    EXPECT_EQ(SortVoxels(loaded.GetTiles(GetStream()).List(GetStream())), SortVoxels(five_tiles));

    AllocateTiles(five_tiles, {2, std::nullopt, std::nullopt})
        .SaveToNvdb(path, VolumeCodec::None, GetStream());
    EXPECT_EQ(Volume::LoadFromNvdb(path, GetStream()).GetTileCount(), 2);
}

TEST_F(VOLUME_allocation, rejects_fixed_volumes_bad_capacities_and_short_masks)
{
    Volume exact = Volume::AllocateByTiles(
        Array<Vec3i>(two_tiles, GetStream()), VolumeTransform{}, 1.5f, GetStream()
    );
    const Array<int32_t> short_mask(std::vector<int32_t>{1}, GetStream());
    const int64_t too_many = int64_t{1} << 32;

    EXPECT_THROW(exact.Rebuild(Array<Vec3i>(two_tiles, GetStream()), GetStream()), ArgumentError);
    EXPECT_THROW(AllocateTiles(two_tiles, {0, std::nullopt, std::nullopt}), ArgumentError);
    EXPECT_THROW(AllocateTiles(two_tiles, {too_many, std::nullopt, std::nullopt}), ArgumentError);
    EXPECT_THROW(AllocateTiles(two_tiles, {1 << 20, std::nullopt, std::nullopt}), ArgumentError);
    EXPECT_THROW(AllocateTiles(two_tiles, eight_tiles, {short_mask, std::nullopt}), ArgumentError);
}
