// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/spatial/bvh/BvhData.h"
#include "chrono_compute/spatial/bvh/kernels/BvhClimb.slang"
#include "chrono_compute/spatial/bvh/kernels/BvhLimits.h"

static const uint sign_bit = 0x80000000u;

uint OrderFloat(float value)
{
    uint bits = asuint(value);
    return (bits & sign_bit) != 0 ? ~bits : bits | sign_bit;
}

float RestoreFloat(uint ordered)
{
    return asfloat((ordered & sign_bit) != 0 ? ordered & ~sign_bit : ~ordered);
}

uint OrderGroup(int group)
{
    return uint(group) ^ sign_bit;
}

Vec3 FindCenter(BvhData bvh, int item)
{
    return 0.5 * bvh.lowers[item] + 0.5 * bvh.uppers[item];
}

struct CenterExtent {
    Vec3 lower;
    Vec3 upper;

    __init(ArrayView<uint32_t> words, int first_word)
    {
        lower = Vec3(0.0);
        upper = Vec3(0.0);
        for (int axis = 0; axis < 3; ++axis)
        {
            lower[axis] = RestoreFloat(words[first_word + axis]);
            upper[axis] = RestoreFloat(~words[first_word + bvh_upper_word_offset + axis]);
        }
    }
}

struct GroupSpan {
    uint first;
    uint last;
}

uint64_t SpreadBits(uint bits)
{
    uint64_t spread = bits;
    spread = (spread | (spread << 16)) & 0x0000ff0000ffull;
    spread = (spread | (spread << 8)) & 0x00f00f00f00full;
    spread = (spread | (spread << 4)) & 0x0c30c30c30c3ull;
    spread = (spread | (spread << 2)) & 0x249249249249ull;
    return spread;
}

uint64_t EncodeMorton(Vec3 center, CenterExtent extent, int axis_bits)
{
    if (!all(isfinite(center)))
        return 0;

    Vec3 size = extent.upper - extent.lower;
    Vec3 scale = select(size > 0.0, 1.0 / size, Vec3(0.0));
    float cell_count = float(1u << axis_bits);
    Vec3 cell = max((center - extent.lower) * scale * cell_count, 0.0);
    uint3 index = min(uint3(cell), (1u << axis_bits) - 1);
    return SpreadBits(index.x) | (SpreadBits(index.y) << 1) | (SpreadBits(index.z) << 2);
}

int CountSignificantBits(uint value)
{
    return value == 0 ? 0 : int(firstbithigh(value)) + 1;
}

uint64_t EncodeSortKey(BvhData bvh, int item, GroupSpan groups, CenterExtent extent, int wanted_axis_bits)
{
    int group_bits = CountSignificantBits(groups.last - groups.first);
    int index_bits = CountSignificantBits(uint(bvh.item_count - 1));
    int free_bits = bvh_deepest_level - group_bits - index_bits;
    int axis_bits = clamp(free_bits / 3, 0, wanted_axis_bits);

    uint64_t group = OrderGroup(LoadGroup(bvh, item)) - groups.first;
    uint64_t morton = EncodeMorton(FindCenter(bvh, item), extent, axis_bits);
    return (group << (3 * axis_bits)) | morton;
}

struct SortedKeys {
    ArrayView<uint64_t> keys;
    int first_position;
    int last_position;

    int CountCommonBits(int first, int second)
    {
        if (second < first_position || second > last_position)
            return -1;

        uint64_t difference = keys[first] ^ keys[second];
        uint high = uint(difference >> 32);
        uint low = uint(difference);
        if (high != 0)
            return 32 - CountSignificantBits(high);
        if (low != 0)
            return 64 - CountSignificantBits(low);
        return 96 - CountSignificantBits(uint(first ^ second));
    }

    int FindOtherEnd(int item, int direction)
    {
        int outside_bits = CountCommonBits(item, item - direction);
        int step = 2;
        while (CountCommonBits(item, item + step * direction) > outside_bits)
            step *= 2;

        int length = 0;
        for (step /= 2; step > 0; step /= 2)
        {
            if (CountCommonBits(item, item + (length + step) * direction) > outside_bits)
                length += step;
        }
        return item + length * direction;
    }

    int FindSplit(int first, int last)
    {
        int common_bits = CountCommonBits(first, last);
        int split = first;
        int step = last - first;
        while (step > 1)
        {
            step = (step + 1) / 2;
            if (split + step < last && CountCommonBits(first, split + step) > common_bits)
                split += step;
        }
        return split;
    }
}

BvhNode MakeEmptyNode(int left_or_first_item, int right_or_negative_item_count)
{
    BvhNode node;
    node.lower = Vec3(0.0);
    node.left_or_first_item = left_or_first_item;
    node.upper = Vec3(0.0);
    node.right_or_negative_item_count = right_or_negative_item_count;
    return node;
}

void LinkInnerNode(BvhData bvh, SortedKeys sorted, int item, int leaf_size)
{
    bool continues_forward =
        sorted.CountCommonBits(item, item + 1) > sorted.CountCommonBits(item, item - 1);
    int other = sorted.FindOtherEnd(item, continues_forward ? 1 : -1);
    int first = min(item, other);
    int last = max(item, other);
    int split = sorted.FindSplit(first, last);

    int left = split == first ? split : bvh.item_count + split;
    int right = split + 1 == last ? last : bvh.item_count + split + 1;
    int node = bvh.item_count + item;
    int item_count = last - first + 1;
    bool is_one_group =
        LoadGroup(bvh, bvh.primitives[first]) == LoadGroup(bvh, bvh.primitives[last]);
    bool is_leaf = item_count <= leaf_size && is_one_group;
    bvh.nodes[node] = is_leaf ? MakeEmptyNode(first, -item_count) : MakeEmptyNode(left, right);
    bvh.parents[left] = node;
    bvh.parents[right] = node;
}
