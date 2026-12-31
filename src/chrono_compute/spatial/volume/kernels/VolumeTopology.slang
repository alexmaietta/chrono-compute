// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/spatial/volume/Volume.slang"

namespace chrono_compute {

static const int64_t upper_key_offset = 2147483648ll;
static const uint64_t upper_key_mask = (1ull << 21) - 1ull;
static const uint upper_table_count = 32768u;
static const uint lower_table_count = 4096u;
static const uint leaf_table_count = 512u;
static const uint mask_word_bits = 32u;
static const uint active_leaf_flag = 2u << 24u;
static const uint full_leaf_extent = 0x00070707u;
static const uint64_t missing_key = ~0ull;
static const uint largest_upper_index = 1u << 28u;

uint64_t MakeUpperKey(int3 ijk)
{
    uint64_t z = uint(int64_t(ijk.z) + upper_key_offset) >> 12;
    uint64_t y = uint(int64_t(ijk.y) + upper_key_offset) >> 12;
    uint64_t x = uint(int64_t(ijk.x) + upper_key_offset) >> 12;
    return z | (y << 21) | (x << 42);
}

int3 FindUpperOrigin(uint64_t key)
{
    int x = int(int64_t(((key >> 42) & upper_key_mask) << 12) - upper_key_offset);
    int y = int(int64_t(((key >> 21) & upper_key_mask) << 12) - upper_key_offset);
    int z = int(int64_t((key & upper_key_mask) << 12) - upper_key_offset);
    return int3(x, y, z);
}

uint64_t MakeHierarchyKey(uint upper, int3 ijk)
{
    return (uint64_t(upper) << 36) | (uint64_t(pnanovdb_upper_coord_to_offset(ijk)) << 21)
        | (uint64_t(pnanovdb_lower_coord_to_offset(ijk)) << 9) | uint64_t(pnanovdb_leaf_coord_to_offset(ijk));
}

int FindKey(Ptr<uint64_t> keys, uint count, uint64_t key)
{
    uint first = 0;
    uint last = count;
    while (first < last)
    {
        uint middle = first + ((last - first) >> 1u);
        if (keys[middle] < key)
            first = middle + 1u;
        else
            last = middle;
    }
    return first < count && keys[first] == key ? int(first) : -1;
}

int RoundHalfUp(float value)
{
    float whole = floor(value);
    return int(whole) + (value - whole >= 0.5f ? 1 : 0);
}

extension VolumePoints {
    bool IsMaskedOut(int point)
    {
        return mask_count > 0 && mask[point] == 0;
    }
}

uint DropMissingKey(Ptr<uint64_t> keys, uint count)
{
    return count > 0u && keys[count - 1u] == missing_key ? count - 1u : count;
}

uint ClampCount(uint count, uint capacity, uint exceeded, Ptr<uint> status)
{
    if (count <= capacity)
        return count;
    InterlockedOr(status[0], exceeded);
    return capacity;
}

extension VolumeBuildData {
    pnanovdb_buf_t GetBuffer()
    {
        return MakeNanoVdbBuffer(grid);
    }

    uint CountLeaves() { return uint(keys.counts[volume_leaf_count_slot]); }
    uint CountLowers() { return uint(keys.counts[volume_lower_count_slot]); }
    uint CountUppers() { return uint(keys.counts[volume_upper_count_slot]); }

    uint64_t CountVoxels()
    {
        if (grid_type == PNANOVDB_GRID_TYPE_ONINDEX)
            return uint64_t(keys.counts[volume_voxel_count_slot]);
        return uint64_t(CountLeaves()) * leaf_table_count;
    }

    pnanovdb_address_t Locate(uint64_t byte_offset)
    {
        pnanovdb_address_t address;
        address.byte_offset = byte_offset;
        return address;
    }

    pnanovdb_root_handle_t GetRoot()
    {
        pnanovdb_root_handle_t root;
        root.address = Locate(root_offset);
        return root;
    }

    pnanovdb_upper_handle_t GetUpper(uint index)
    {
        pnanovdb_upper_handle_t upper;
        upper.address = Locate(upper_offset + uint64_t(index) * PNANOVDB_GRID_TYPE_GET(grid_type, upper_size));
        return upper;
    }

    pnanovdb_lower_handle_t GetLower(uint index)
    {
        pnanovdb_lower_handle_t lower;
        lower.address = Locate(lower_offset + uint64_t(index) * PNANOVDB_GRID_TYPE_GET(grid_type, lower_size));
        return lower;
    }

    pnanovdb_leaf_handle_t GetLeaf(uint index)
    {
        pnanovdb_leaf_handle_t leaf;
        leaf.address = Locate(leaf_offset + uint64_t(index) * PNANOVDB_GRID_TYPE_GET(grid_type, leaf_size));
        return leaf;
    }

    void Clear(uint64_t byte_offset, uint64_t byte_count, uint thread, uint thread_count)
    {
        for (uint64_t word = thread; word < byte_count / 4u; word += thread_count)
            pnanovdb_write_uint32(GetBuffer(), Locate(byte_offset + 4u * word), 0u);
    }

    void Report(uint flags)
    {
        InterlockedOr(status[0], flags);
    }

    bool HoldsValues()
    {
        return grid_type != PNANOVDB_GRID_TYPE_INDEX && grid_type != PNANOVDB_GRID_TYPE_ONINDEX;
    }

    Ptr<uint> LocateWord(pnanovdb_address_t address)
    {
        return Ptr<uint>(grid + address.byte_offset);
    }

    Ptr<int> LocateInt(pnanovdb_address_t address, uint byte_offset)
    {
        return Ptr<int>(grid + address.byte_offset + byte_offset);
    }

    void WriteBackground(pnanovdb_address_t address)
    {
        for (uint word = 0; word < value_size / 4u; ++word)
            pnanovdb_write_uint32(GetBuffer(), pnanovdb_address_offset(address, 4u * word), background[word]);
    }

    void FillMask(pnanovdb_address_t node, uint mask_offset, uint bit_count)
    {
        for (uint word = 0; word < bit_count / mask_word_bits; ++word)
            pnanovdb_write_uint32(GetBuffer(), pnanovdb_address_offset(node, mask_offset + 4u * word), ~0u);
    }

    void SetMaskBit(pnanovdb_address_t node, uint mask_offset, uint bit)
    {
        pnanovdb_address_t word = pnanovdb_address_offset(node, mask_offset + 4u * (bit / mask_word_bits));
        InterlockedOr(*LocateWord(word), 1u << (bit % mask_word_bits));
    }

    void SetBox(pnanovdb_address_t node, int3 low, int3 high)
    {
        pnanovdb_write_coord(GetBuffer(), pnanovdb_address_offset(node, 0u), low);
        pnanovdb_write_coord(GetBuffer(), pnanovdb_address_offset(node, 12u), high);
    }

    void SetEmptyBox(pnanovdb_address_t node)
    {
        static const int largest_int = 2147483647;
        SetBox(node, int3(largest_int), int3(-largest_int - 1));
    }

    void GrowBox(pnanovdb_address_t node, int3 low, int3 high)
    {
        InterlockedMin(*LocateInt(node, 0u), low.x);
        InterlockedMin(*LocateInt(node, 4u), low.y);
        InterlockedMin(*LocateInt(node, 8u), low.z);
        InterlockedMax(*LocateInt(node, 12u), high.x);
        InterlockedMax(*LocateInt(node, 16u), high.y);
        InterlockedMax(*LocateInt(node, 20u), high.z);
    }

    uint64_t ReadLeafMaskWord(pnanovdb_leaf_handle_t leaf, uint word)
    {
        return pnanovdb_read_uint64(GetBuffer(), pnanovdb_address_offset(leaf.address, PNANOVDB_LEAF_OFF_VALUE_MASK + 8u * word));
    }

    pnanovdb_address_t LocateLeafIndexOffset(pnanovdb_leaf_handle_t leaf)
    {
        return pnanovdb_address_offset(leaf.address, PNANOVDB_GRID_TYPE_GET(grid_type, leaf_off_table));
    }

    pnanovdb_address_t LocateLeafIndexPrefix(pnanovdb_leaf_handle_t leaf)
    {
        return pnanovdb_address_offset(leaf.address, PNANOVDB_GRID_TYPE_GET(grid_type, leaf_off_table) + 8u);
    }
}

uint FindLowestBit(uint64_t word)
{
    uint low = uint(word);
    return low != 0u ? firstbitlow(low) : 32u + firstbitlow(uint(word >> 32u));
}

uint FindHighestBit(uint64_t word)
{
    uint high = uint(word >> 32u);
    return high != 0u ? 32u + firstbithigh(high) : firstbithigh(uint(word));
}

uint CountBits(uint64_t word)
{
    return countbits(uint(word)) + countbits(uint(word >> 32u));
}

int3 FindLeafBoxHigh(pnanovdb_buf_t buf, pnanovdb_leaf_handle_t leaf)
{
    int3 low = pnanovdb_leaf_get_bbox_min(buf, leaf);
    uint extent = pnanovdb_leaf_get_bbox_dif_and_flags(buf, leaf);
    return low + int3(int(extent & 0xffu), int((extent >> 8u) & 0xffu), int((extent >> 16u) & 0xffu));
}

void FitLeafBox(VolumeBuildData build, pnanovdb_leaf_handle_t leaf)
{
    static const uint mask_words = 8u;
    static const uint no_row = 8u;
    static const int origin_mask = ~7;

    uint64_t rows = 0u;
    uint first_x = no_row;
    uint last_x = no_row;
    for (uint x = 0; x < mask_words; ++x)
    {
        uint64_t word = build.ReadLeafMaskWord(leaf, x);
        if (word == 0u)
            continue;
        rows |= word;
        if (first_x == no_row)
            first_x = x;
        last_x = x;
    }

    pnanovdb_buf_t buf = build.GetBuffer();
    uint flags = pnanovdb_leaf_get_bbox_dif_and_flags(buf, leaf) >> 24u;
    if (rows == 0u)
    {
        pnanovdb_leaf_set_bbox_dif_and_flags(buf, leaf, (flags & ~2u) << 24u);
        return;
    }

    uint column_bits = uint(rows) | uint(rows >> 32u);
    column_bits = (column_bits & 0xffffu) | (column_bits >> 16u);
    column_bits = (column_bits & 0xffu) | (column_bits >> 8u);

    int3 low = pnanovdb_leaf_get_bbox_min(buf, leaf) & origin_mask;
    low += int3(int(first_x), int(FindLowestBit(rows) >> 3u), int(firstbitlow(column_bits)));
    pnanovdb_leaf_set_bbox_min(buf, leaf, low);

    uint x_extent = last_x - first_x;
    uint y_extent = (FindHighestBit(rows) >> 3u) - (FindLowestBit(rows) >> 3u);
    uint z_extent = firstbithigh(column_bits) - firstbitlow(column_bits);
    pnanovdb_leaf_set_bbox_dif_and_flags(
        buf, leaf, x_extent | (y_extent << 8u) | (z_extent << 16u) | ((flags | 2u) << 24u));
}

}  // namespace chrono_compute
