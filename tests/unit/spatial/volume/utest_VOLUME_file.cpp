// SPDX-License-Identifier: BSD-3-Clause

#include <cstdint>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <iterator>
#include <optional>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/spatial/volume/Volume.h"
#include "nanovdb/PNanoVDB.h"
#include "support/DeviceTest.h"
#include "support/TemporaryFile.h"

using namespace chrono_compute;

namespace {

constexpr size_t file_header_size = 16;
constexpr size_t file_grid_metadata_size = 176;
constexpr size_t file_codec_offset = 14;
constexpr size_t unnamed_grid_offset = file_header_size + file_grid_metadata_size + 1;

const std::vector<Vec3i> tiles = {{0, 0, 0}, {8, 0, 8}, {-16, 24, 0}};
const std::vector<float> densities = {1.5f, -2.0f, 4.0f};

template <typename T>
T Load(const std::vector<uint8_t>& bytes, size_t offset)
{
    T value;
    std::memcpy(&value, bytes.data() + offset, sizeof(T));
    return value;
}

template <typename T>
void Store(std::vector<uint8_t>& bytes, size_t offset, const T& value)
{
    std::memcpy(bytes.data() + offset, &value, sizeof(T));
}

std::vector<float> ListComponents(const Vec3& vector)
{
    return {vector.x, vector.y, vector.z};
}

std::vector<uint8_t> ReadFile(const std::filesystem::path& path)
{
    std::ifstream input(path, std::ios::binary);
    return std::vector<uint8_t>(
        (std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>()
    );
}

std::vector<uint8_t> JoinGridsWithFeature(
    std::vector<uint8_t> first,
    const std::vector<uint8_t>& second
)
{
    constexpr size_t alignment = 32;

    const size_t table_offset = first.size();
    const size_t data_offset = table_offset + PNANOVDB_GRIDBLINDMETADATA_SIZE;
    const size_t feature_bytes = densities.size() * sizeof(float);
    const size_t grid_size = (data_offset + feature_bytes + alignment - 1) / alignment * alignment;

    pnanovdb_gridblindmetadata_t feature = {};
    feature.data_offset = PNANOVDB_GRIDBLINDMETADATA_SIZE;
    feature.value_count = densities.size();
    feature.value_size = sizeof(float);
    feature.data_type = PNANOVDB_GRID_TYPE_FLOAT;
    std::memcpy(feature.name, "density", sizeof("density"));

    first.resize(grid_size);
    Store(first, table_offset, feature);
    std::memcpy(first.data() + data_offset, densities.data(), feature_bytes);

    pnanovdb_grid_t grid = Load<pnanovdb_grid_t>(first, 0);
    grid.grid_size = grid_size;
    grid.grid_count = 2;
    grid.blind_metadata_offset = static_cast<int64_t>(table_offset);
    grid.blind_metadata_count = 1;
    Store(first, 0, grid);

    std::vector<uint8_t> joined = first;
    joined.insert(joined.end(), second.begin(), second.end());

    pnanovdb_grid_t next = Load<pnanovdb_grid_t>(joined, grid_size);
    next.grid_index = 1;
    next.grid_count = 2;
    Store(joined, grid_size, next);
    return joined;
}

}  // namespace

class VOLUME_file : public DeviceTest {
  protected:
    static Volume MakeTiles(const std::optional<VolumeValue>& background)
    {
        return Volume::AllocateByTiles(
            Array<Vec3i>(tiles, GetStream()),
            VolumeTransform::FromVoxelSize({0.5f, 1.0f, 2.0f}, {1.0f, -2.0f, 3.0f}),
            background,
            GetStream()
        );
    }

    static std::vector<uint8_t> ListGrid(const Volume& volume)
    {
        return volume.GetArray().List(GetStream());
    }

    static std::vector<uint8_t> SaveUncompressed(const Volume& volume)
    {
        const TemporaryFile file(".nvdb");
        const std::filesystem::path& path = file.GetPath();
        volume.SaveToNvdb(path, VolumeCodec::None, GetStream());
        return ReadFile(path);
    }
};

TEST_F(VOLUME_file, round_trips_every_grid_type_through_both_codecs)
{
    const std::vector<std::optional<VolumeValue>> backgrounds = {
        int32_t{-3},
        uint32_t{7},
        int64_t{-9},
        2.5f,
        4.5,
        Vec3{1.0f, 2.0f, 3.0f},
        Vec3d{1.0, 2.0, 3.0},
        Vec4{1.0f, 2.0f, 3.0f, 4.0f},
        Vec4d{1.0, 2.0, 3.0, 4.0},
        std::nullopt
    };
    std::vector<Volume> volumes;
    for (const std::optional<VolumeValue>& background : backgrounds)
        volumes.push_back(MakeTiles(background));
    volumes.push_back(
        Volume::AllocateByVoxels(Array<Vec3i>(tiles, GetStream()), VolumeTransform{}, GetStream())
    );

    for (const Volume& volume : volumes)
    {
        SCOPED_TRACE(volume.GetGridInfo().type_str);
        for (const VolumeCodec codec : {VolumeCodec::None, VolumeCodec::Zip})
        {
            const TemporaryFile file(".nvdb");
            const std::filesystem::path& path = file.GetPath();
            volume.SaveToNvdb(path, codec, GetStream());

            EXPECT_EQ(ListGrid(Volume::LoadFromNvdb(path, GetStream())), ListGrid(volume));
            EXPECT_EQ(
                ListGrid(Volume::LoadFromNvdb(ReadFile(path), GetStream())), ListGrid(volume)
            );
        }
    }
}

TEST_F(VOLUME_file, describes_a_built_grid)
{
    const Volume volume = MakeTiles(2.5f);
    const VolumeGridInfo info = volume.GetGridInfo();

    const Mat33& matrix = info.transform_matrix;
    EXPECT_EQ(info.name, "");
    EXPECT_EQ(info.size_in_bytes, volume.GetArray().GetSize());
    EXPECT_EQ(info.grid_index, 0u);
    EXPECT_EQ(info.grid_count, 1u);
    EXPECT_EQ(info.type_str, "float");
    EXPECT_EQ(ListComponents(info.translation), (std::vector<float>{1.0f, -2.0f, 3.0f}));
    EXPECT_EQ(ListComponents(matrix.rows[0]), (std::vector<float>{0.5f, 0.0f, 0.0f}));
    EXPECT_EQ(ListComponents(matrix.rows[1]), (std::vector<float>{0.0f, 1.0f, 0.0f}));
    EXPECT_EQ(ListComponents(matrix.rows[2]), (std::vector<float>{0.0f, 0.0f, 2.0f}));
    EXPECT_EQ(volume.GetFeatureArrayCount(), 0);
    EXPECT_THROW(volume.GetFeatureArrayInfo(0), IndexError);
    EXPECT_FALSE(volume.LoadNextGrid(GetStream()));
}

TEST_F(VOLUME_file, reads_feature_arrays_and_later_grids_of_one_buffer)
{
    const Volume index =
        Volume::AllocateByVoxels(Array<Vec3i>(tiles, GetStream()), VolumeTransform{}, GetStream());
    const std::vector<uint8_t> first_grid = ListGrid(MakeTiles(2.5f));
    const std::vector<uint8_t> joined = JoinGridsWithFeature(first_grid, ListGrid(index));
    const Volume first(Array<uint8_t>(joined, GetStream()), GetStream());

    const VolumeFeatureArrayInfo feature = first.GetFeatureArrayInfo(0);
    const uint64_t data_offset = first_grid.size() + PNANOVDB_GRIDBLINDMETADATA_SIZE;
    EXPECT_EQ(first.GetFeatureArrayCount(), 1);
    EXPECT_EQ(feature.name, "density");
    EXPECT_EQ(feature.ptr, first.GetId() + data_offset);
    EXPECT_EQ(feature.value_size, sizeof(float));
    EXPECT_EQ(feature.value_count, densities.size());
    EXPECT_EQ(feature.type_str, "float");
    EXPECT_EQ(Array<float>(first.GetFeatureArray(0, std::nullopt)).List(GetStream()), densities);
    EXPECT_EQ(first.GetFeatureArray(0, dtype_for<uint8_t>).GetShape()[0], 12);
    EXPECT_THROW(first.GetFeatureArray(0, dtype_for<Vec3d>), ArgumentError);
    EXPECT_THROW(first.GetFeatureArray(1, std::nullopt), IndexError);

    const std::optional<Volume> second = first.LoadNextGrid(GetStream());
    ASSERT_TRUE(second);
    EXPECT_EQ(second->GetGridInfo().grid_index, 1u);
    EXPECT_EQ(second->GetGridInfo().type_str, "OnIndex");
    const uint64_t first_size = first.GetGridInfo().size_in_bytes;
    EXPECT_EQ(second->GetId(), first.GetId() + first_size);
    EXPECT_EQ(ListGrid(*second), std::vector<uint8_t>(joined.begin() + first_size, joined.end()));
    EXPECT_FALSE(second->LoadNextGrid(GetStream()));
}

TEST_F(VOLUME_file, saves_every_grid_from_the_first_one)
{
    const Volume index =
        Volume::AllocateByVoxels(Array<Vec3i>(tiles, GetStream()), VolumeTransform{}, GetStream());
    const std::vector<uint8_t> joined =
        JoinGridsWithFeature(ListGrid(MakeTiles(2.5f)), ListGrid(index));
    const Volume first(Array<uint8_t>(joined, GetStream()), GetStream());
    const TemporaryFile file(".nvdb");
    const std::filesystem::path& path = file.GetPath();

    first.SaveToNvdb(path, VolumeCodec::Zip, GetStream());

    EXPECT_EQ(ListGrid(Volume::LoadFromNvdb(path, GetStream())), joined);
    EXPECT_THROW(
        first.LoadNextGrid(GetStream())->SaveToNvdb(path, VolumeCodec::None, GetStream()),
        ArgumentError
    );
}

TEST_F(VOLUME_file, rejects_foreign_truncated_and_compressed_files)
{
    const std::vector<uint8_t> file = SaveUncompressed(MakeTiles(2.5f));

    const std::vector<uint8_t> foreign(file.size(), 0);
    const std::vector<uint8_t> truncated(file.begin(), file.end() - 1);
    std::vector<uint8_t> blosc = file;
    Store(blosc, file_codec_offset, uint16_t{2});

    EXPECT_THROW(Volume::LoadFromNvdb(foreign, GetStream()), ArgumentError);
    EXPECT_THROW(Volume::LoadFromNvdb(truncated, GetStream()), ArgumentError);
    EXPECT_THROW(Volume::LoadFromNvdb(blosc, GetStream()), UnsupportedError);
    EXPECT_THROW(
        Volume::LoadFromNvdb(TemporaryFile(".nvdb").GetPath(), GetStream()), ArgumentError
    );
}

TEST_F(VOLUME_file, validates_grids_before_loading_them)
{
    const std::vector<uint8_t> file = SaveUncompressed(MakeTiles(2.5f));
    const pnanovdb_grid_t grid = Load<pnanovdb_grid_t>(file, unnamed_grid_offset);
    const size_t tree_offset = unnamed_grid_offset + PNANOVDB_GRID_SIZE;

    std::vector<uint8_t> misplaced_leaves = file;
    const pnanovdb_tree_t tree = Load<pnanovdb_tree_t>(file, tree_offset);
    Store(misplaced_leaves, tree_offset, tree.node_offset_leaf + 4);

    std::vector<uint8_t> depth_first = file;
    pnanovdb_grid_t unordered = grid;
    unordered.flags &= ~uint32_t{PNANOVDB_GRID_FLAGS_IS_BREADTH_FIRST};
    Store(depth_first, unnamed_grid_offset, unordered);

    std::vector<uint8_t> oversized = file;
    pnanovdb_grid_t grown = grid;
    grown.grid_size += 32;
    Store(oversized, unnamed_grid_offset, grown);
    const std::vector<uint8_t> oversized_grid(
        oversized.begin() + unnamed_grid_offset, oversized.end()
    );

    EXPECT_THROW(Volume::LoadFromNvdb(misplaced_leaves, GetStream()), ArgumentError);
    EXPECT_THROW(Volume::LoadFromNvdb(depth_first, GetStream()), UnsupportedError);
    EXPECT_THROW(Volume(Array<uint8_t>(oversized_grid, GetStream()), GetStream()), ArgumentError);
}
