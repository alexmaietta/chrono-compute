// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/types/DevicePointer.h"
#include "chrono_compute/runtime/types/Vector.h"

namespace chrono_compute {

static const int32_t bvh_deepest_level = 63;
static const int32_t bvh_stack_size = 256;

struct BvhNode {
    Vec3 lower;
    int32_t left_or_first_item;
    Vec3 upper;
    int32_t right_or_negative_item_count;
};

struct BvhData {
    DevicePointer<BvhNode> nodes;
    DevicePointer<int32_t> parents;
    DevicePointer<uint32_t> visits;
    DevicePointer<int32_t> primitives;
    DevicePointer<Vec3> lowers;
    DevicePointer<Vec3> uppers;
    DevicePointer<int32_t> groups;
    int32_t item_count;
    int32_t root;
};

#ifdef __SLANG__
float4 LoadAlignedVector(Ptr<float4> source)
{
    __target_switch
    {
    case cuda:
        __intrinsic_asm "LoadAlignedVector($0)";
    default:
        return loadAligned<16>(source);
    }
}

extension BvhNode
{
    bool IsLeaf()
    {
        return right_or_negative_item_count < 0;
    }

    int GetLeft()
    {
        return left_or_first_item;
    }

    int GetRight()
    {
        return right_or_negative_item_count;
    }

    int GetFirstItem()
    {
        return left_or_first_item;
    }

    int GetEndItem()
    {
        return left_or_first_item - right_or_negative_item_count;
    }
}

extension BvhData
{
    bool HasItemBounds()
    {
        return uint64_t(lowers) != 0;
    }

    bool HasGroups()
    {
        return uint64_t(groups) != 0;
    }

    BvhNode LoadNode(int index)
    {
        Ptr<float4> halves = Ptr<float4>(uint64_t(nodes + index));
        float4 lower_half = LoadAlignedVector(halves);
        float4 upper_half = LoadAlignedVector(halves + 1);

        BvhNode node;
        node.lower = lower_half.xyz;
        node.left_or_first_item = asint(lower_half.w);
        node.upper = upper_half.xyz;
        node.right_or_negative_item_count = asint(upper_half.w);
        return node;
    }
}
#endif

}  // namespace chrono_compute
