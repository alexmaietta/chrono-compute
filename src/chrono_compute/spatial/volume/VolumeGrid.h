// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <algorithm>
#include <array>
#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

#include "chrono_compute/runtime/types/DataType.h"
#include "chrono_compute/spatial/volume/Volume.h"
#include "nanovdb/PNanoVDB.h"

namespace chrono_compute {

struct VolumeGridKind {
    uint32_t grid_type;
    uint32_t value_size;
    std::array<uint32_t, 8> background;
};

struct VolumeGridHeader {
    pnanovdb_grid_t grid;
    pnanovdb_tree_t tree;
    std::vector<pnanovdb_gridblindmetadata_t> features;
    std::optional<VolumeGridKind> rebuild_kind = std::nullopt;
};

template <typename T>
T ReadBytes(const uint8_t* bytes)
{
    T value;
    std::memcpy(&value, bytes, sizeof(T));
    return value;
}

template <size_t N>
std::string ReadName(const pnanovdb_uint32_t (&name)[N])
{
    const char* begin = reinterpret_cast<const char*>(name);
    return std::string(begin, std::find(begin, begin + sizeof(name), '\0'));
}

std::string NameGridType(uint32_t grid_type);
std::optional<DataType> FindGridDtype(uint32_t grid_type);
bool ListsActiveVoxels(uint32_t grid_type);
VolumeTransform ReadTransform(const pnanovdb_grid_t& grid);

bool HasValidGridMetadata(const pnanovdb_grid_t& grid, uint64_t available_size);
bool HasValidFeatureMetadata(const VolumeGridHeader& header);
void RequireValidGrids(const std::vector<uint8_t>& grids);

}  // namespace chrono_compute
