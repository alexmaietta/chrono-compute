// SPDX-License-Identifier: BSD-3-Clause

#include <cstring>
#include <fstream>
#include <iterator>
#include <limits>
#include <string>
#include <vector>

#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/MemoryReport.h"
#include "chrono_compute/spatial/volume/Volume.h"
#include "chrono_compute/spatial/volume/VolumeGrid.h"
#include "miniz.h"
#include "nanovdb/PNanoVDB.h"

namespace chrono_compute {

namespace {

constexpr uint16_t file_codec_none = 0;
constexpr uint16_t file_codec_zip = 1;
constexpr uint16_t file_codec_blosc = 2;
constexpr uint64_t array_byte_limit = std::numeric_limits<int32_t>::max();

struct NvdbFileHeader {
    uint64_t magic;
    uint32_t version;
    uint16_t grid_count;
    uint16_t codec;
};

struct NvdbGridMetadata {
    uint64_t grid_size;
    uint64_t file_size;
    uint64_t name_key;
    uint64_t voxel_count;
    uint32_t grid_type;
    uint32_t grid_class;
    double world_bbox[6];
    uint32_t index_bbox[6];
    double voxel_size[3];
    uint32_t name_size;
    uint32_t node_count[4];
    uint32_t tile_count[3];
    uint16_t codec;
    uint16_t padding;
    uint32_t version;
};

static_assert(sizeof(NvdbFileHeader) == 16, "NanoVDB file headers take 16 bytes");
static_assert(sizeof(NvdbGridMetadata) == 176, "NanoVDB grid metadata takes 176 bytes");

struct NvdbGrid {
    NvdbGridMetadata metadata;
    std::string name;
    std::vector<uint8_t> payload;
};

class FileReader {
  public:
    explicit FileReader(const std::vector<uint8_t>& file)
        : m_file(file)
    {
    }

    template <typename T>
    T Read()
    {
        return ReadBytes<T>(Take(sizeof(T)));
    }

    const uint8_t* Take(uint64_t count)
    {
        if (count > m_file.size() - m_offset)
            throw ArgumentError("The NanoVDB file ends early, after {} bytes", m_file.size());

        const uint8_t* bytes = m_file.data() + m_offset;
        m_offset += count;
        return bytes;
    }

  private:
    const std::vector<uint8_t>& m_file;
    uint64_t m_offset = 0;
};

template <typename T>
void Append(std::vector<uint8_t>& bytes, const T& value)
{
    const uint8_t* begin = reinterpret_cast<const uint8_t*>(&value);
    bytes.insert(bytes.end(), begin, begin + sizeof(T));
}

std::vector<uint8_t> Decompress(const uint8_t* chunk, uint64_t chunk_size, uint64_t grid_size)
{
    std::vector<uint8_t> bytes(grid_size);
    mz_ulong size = static_cast<mz_ulong>(grid_size);
    const int status = mz_uncompress(bytes.data(), &size, chunk, static_cast<mz_ulong>(chunk_size));
    if (status != MZ_OK || size != grid_size)
        throw ArgumentError(
            "A zip chunk of the NanoVDB file doesn't hold its {} byte grid", grid_size
        );
    return bytes;
}

std::vector<uint8_t> Compress(const uint8_t* bytes, uint64_t size)
{
    mz_ulong compressed_size = mz_compressBound(static_cast<mz_ulong>(size));
    std::vector<uint8_t> compressed(compressed_size);
    const int status = mz_compress2(
        compressed.data(), &compressed_size, bytes, static_cast<mz_ulong>(size), MZ_DEFAULT_LEVEL
    );
    if (status != MZ_OK)
        throw Error("Compressing a {} byte grid failed with zip status {}", size, status);

    compressed.resize(compressed_size);
    return compressed;
}

std::vector<uint8_t> ReadGrid(FileReader& reader, const NvdbGridMetadata& grid, uint16_t codec)
{
    if (grid.grid_size > array_byte_limit)
        throw ArgumentError(
            "A NanoVDB grid of {} bytes is more than an array holds", grid.grid_size
        );

    if (codec == file_codec_none)
    {
        const uint8_t* bytes = reader.Take(grid.file_size);
        return std::vector<uint8_t>(bytes, bytes + grid.file_size);
    }

    const uint64_t chunk_size = reader.Read<uint64_t>();
    return Decompress(reader.Take(chunk_size), chunk_size, grid.grid_size);
}

std::vector<uint8_t> ReadGrids(const std::vector<uint8_t>& file)
{
    constexpr uint32_t file_major_version = 32;

    FileReader reader(file);
    const NvdbFileHeader header = reader.Read<NvdbFileHeader>();
    const bool has_magic =
        header.magic == PNANOVDB_MAGIC_NUMBER || header.magic == PNANOVDB_MAGIC_FILE;
    if (!has_magic)
        throw ArgumentError("The data doesn't start with a NanoVDB file header");
    if (pnanovdb_version_get_major(header.version) != file_major_version)
        throw ArgumentError(
            "Volumes read NanoVDB files of version {}, not {}",
            file_major_version,
            pnanovdb_version_get_major(header.version)
        );
    if (header.codec == file_codec_blosc)
        throw UnsupportedError("Volumes read NanoVDB files saved without compression or with zip");
    if (header.codec != file_codec_none && header.codec != file_codec_zip)
        throw ArgumentError("The NanoVDB file uses unknown codec {}", header.codec);

    std::vector<NvdbGridMetadata> metadata(header.grid_count);
    for (NvdbGridMetadata& grid : metadata)
    {
        grid = reader.Read<NvdbGridMetadata>();
        reader.Take(grid.name_size);
    }

    std::vector<uint8_t> grids;
    for (const NvdbGridMetadata& grid : metadata)
    {
        const std::vector<uint8_t> bytes = ReadGrid(reader, grid, header.codec);
        grids.insert(grids.end(), bytes.begin(), bytes.end());
    }
    return grids;
}

pnanovdb_grid_t ReadGridAt(const std::vector<uint8_t>& grids, uint64_t offset)
{
    if (PNANOVDB_GRID_SIZE > grids.size() - offset)
        throw ArgumentError("The volume's buffer ends inside a grid header at byte {}", offset);

    const pnanovdb_grid_t grid = ReadBytes<pnanovdb_grid_t>(grids.data() + offset);
    if (grid.grid_size > grids.size() - offset)
        throw ArgumentError("The volume's buffer ends inside a grid at byte {}", offset);
    return grid;
}

NvdbGrid DescribeGrid(
    const std::vector<uint8_t>& grids,
    uint64_t offset,
    const NvdbFileHeader& header
)
{
    const pnanovdb_grid_t grid = ReadGridAt(grids, offset);
    const uint8_t* bytes = grids.data() + offset;

    NvdbGrid described = {};
    described.name = ReadName(grid.grid_name);
    described.payload = header.codec == file_codec_zip
                            ? Compress(bytes, grid.grid_size)
                            : std::vector<uint8_t>(bytes, bytes + grid.grid_size);

    NvdbGridMetadata& metadata = described.metadata;
    metadata.grid_size = grid.grid_size;
    metadata.file_size = described.payload.size();
    metadata.grid_type = grid.grid_type;
    metadata.grid_class = grid.grid_class;
    std::memcpy(metadata.world_bbox, grid.world_bbox, sizeof(metadata.world_bbox));
    std::memcpy(metadata.voxel_size, grid.voxel_size, sizeof(metadata.voxel_size));
    metadata.name_size = static_cast<uint32_t>(described.name.size() + 1);
    metadata.codec = header.codec;
    metadata.version = header.version;
    return described;
}

std::vector<uint8_t> JoinFile(const NvdbFileHeader& header, const std::vector<NvdbGrid>& grids)
{
    std::vector<uint8_t> file;
    Append(file, header);
    for (const NvdbGrid& grid : grids)
    {
        Append(file, grid.metadata);
        file.insert(file.end(), grid.name.begin(), grid.name.end());
        file.push_back(0);
    }

    for (const NvdbGrid& grid : grids)
    {
        if (header.codec == file_codec_zip)
            Append(file, uint64_t{grid.metadata.file_size});
        file.insert(file.end(), grid.payload.begin(), grid.payload.end());
    }
    return file;
}

std::vector<uint8_t> WriteFile(const std::vector<uint8_t>& grids, uint16_t codec)
{
    constexpr uint32_t written_minor_version = 3;
    constexpr uint32_t written_patch_version = 3;

    const pnanovdb_grid_t first = ReadGridAt(grids, 0);
    if (first.grid_index > 0)
        throw ArgumentError(
            "Saving starts from a buffer's first grid, so save the volume this one was loaded from"
        );

    const NvdbFileHeader header = {
        PNANOVDB_MAGIC_NUMBER,
        pnanovdb_make_version(
            PNANOVDB_MAJOR_VERSION_NUMBER, written_minor_version, written_patch_version
        ),
        static_cast<uint16_t>(first.grid_count),
        codec
    };

    std::vector<NvdbGrid> described;
    uint64_t offset = 0;
    for (uint32_t index = 0; index < first.grid_count; ++index)
    {
        described.push_back(DescribeGrid(grids, offset, header));
        offset += described.back().metadata.grid_size;
    }
    return JoinFile(header, described);
}

}  // namespace

Volume Volume::LoadFromNvdb(const std::vector<uint8_t>& file, const Stream& stream)
{
    const ScopedMemoryLabel label("volume");
    const std::vector<uint8_t> grids = ReadGrids(file);
    if (grids.size() > array_byte_limit)
        throw ArgumentError("NanoVDB grids of {} bytes are more than an array holds", grids.size());

    RequireValidGrids(grids);
    return Volume(Array<uint8_t>(grids, stream), stream);
}

Volume Volume::LoadFromNvdb(const std::filesystem::path& path, const Stream& stream)
{
    std::ifstream input(path, std::ios::binary);
    if (!input)
        throw ArgumentError("Can't open the NanoVDB file {}", path.string());

    const std::vector<uint8_t> file(
        (std::istreambuf_iterator<char>(input)), std::istreambuf_iterator<char>()
    );
    return LoadFromNvdb(file, stream);
}

void Volume::SaveToNvdb(
    const std::filesystem::path& path,
    VolumeCodec codec,
    const Stream& stream
) const
{
    const uint16_t file_codec = codec == VolumeCodec::Zip ? file_codec_zip : file_codec_none;
    const std::vector<uint8_t> file = WriteFile(m_data.List(stream), file_codec);

    std::ofstream output(path, std::ios::binary);
    if (!output)
        throw ArgumentError("Can't open {} to save a volume", path.string());
    output.write(
        reinterpret_cast<const char*>(file.data()), static_cast<std::streamsize>(file.size())
    );
}

}  // namespace chrono_compute
