// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/spatial/bvh/Bvh.slang"

T LoadCoherently<T, let word_count : int>(Ptr<T> source)
{
    Ptr<Atomic<uint>> words = Ptr<Atomic<uint>>(uint64_t(source));
    uint values[word_count];
    for (int word = 0; word < word_count; ++word)
        values[word] = words[word].load();
    return reinterpret<T>(values);
}

void StoreCoherently<T, let word_count : int>(Ptr<T> target, T value)
{
    Ptr<Atomic<uint>> words = Ptr<Atomic<uint>>(uint64_t(target));
    uint values[word_count] = reinterpret<uint[word_count]>(value);
    for (int word = 0; word < word_count; ++word)
        words[word].store(values[word]);
}

struct NodeBounds {
    Vec3 lower;
    Vec3 upper;

    [mutating] void Include(NodeBounds other)
    {
        lower = min(lower, other.lower);
        upper = max(upper, other.upper);
    }
}

NodeBounds LoadNodeBounds(BvhData bvh, int node)
{
    Ptr<BvhNode> source = bvh.nodes + node;
    NodeBounds bounds = {LoadCoherently<Vec3, 3>(&source.lower),
                         LoadCoherently<Vec3, 3>(&source.upper)};
    return bounds;
}

void StoreNodeBounds(BvhData bvh, int node, NodeBounds bounds)
{
    Ptr<BvhNode> target = bvh.nodes + node;
    StoreCoherently<Vec3, 3>(&target.lower, bounds.lower);
    StoreCoherently<Vec3, 3>(&target.upper, bounds.upper);
}

NodeBounds UniteChildren(BvhData bvh, int node)
{
    BvhNode inner = bvh.nodes[node];
    NodeBounds bounds = LoadNodeBounds(bvh, inner.GetLeft());
    bounds.Include(LoadNodeBounds(bvh, inner.GetRight()));
    return bounds;
}

int LoadGroup(BvhData bvh, int item)
{
    if (!bvh.HasGroups())
        return 0;
    return bvh.groups[item];
}

bool IsInChosenGroup(BvhData bvh, ArrayView<Bool> mask, int position)
{
    int group = LoadGroup(bvh, bvh.primitives[position]);
    return group >= 0 && group < Length(mask) && bool(mask[group]);
}

interface BvhClimber {
    void WriteLeaf(int leaf);
    void WriteInner(int node);
}

struct BoundsClimber : BvhClimber {
    BvhData bvh;

    void WriteLeaf(int leaf)
    {
        BvhNode node = bvh.nodes[leaf];
        NodeBounds bounds = {Vec3(bvh_infinity), Vec3(-bvh_infinity)};
        for (int position = node.GetFirstItem(); position < node.GetEndItem(); ++position)
        {
            int primitive = bvh.primitives[position];
            NodeBounds item = {bvh.lowers[primitive], bvh.uppers[primitive]};
            bounds.Include(item);
        }
        StoreNodeBounds(bvh, leaf, bounds);
    }

    void WriteInner(int node)
    {
        StoreNodeBounds(bvh, node, UniteChildren(bvh, node));
    }
}

int FindOutermostLeaf(BvhData bvh, int leaf)
{
    int outermost = leaf;
    for (int parent = bvh.parents[leaf]; parent >= 0 && bvh.nodes[parent].IsLeaf();
         parent = bvh.parents[parent])
        outermost = parent;
    return outermost;
}

void ClimbFromLeaf<Climber : BvhClimber>(BvhData bvh, int leaf, Climber climber)
{
    int outermost = FindOutermostLeaf(bvh, leaf);
    bool is_first_item = bvh.nodes[outermost].GetFirstItem() == leaf;
    if (!is_first_item)
        return;

    climber.WriteLeaf(outermost);
    for (int node = bvh.parents[outermost]; node >= 0; node = bvh.parents[node])
    {
        AllMemoryBarrier();
        Ptr<uint> visits = bvh.visits + (node - bvh.item_count);
        uint earlier_visits;
        InterlockedAdd(*visits, 1u, earlier_visits);
        bool awaits_sibling = earlier_visits == 0;
        if (awaits_sibling)
            return;

        *visits = 0u;
        AllMemoryBarrier();
        climber.WriteInner(node);
    }
}

static const uint claimed_leaf_mark = 1;
static const uint left_child_mark = 1;
static const uint right_child_mark = 2;
static const uint both_children_marks = left_child_mark | right_child_mark;

void MarkPathFromLeaf(BvhData bvh, ArrayView<uint> marks, int position)
{
    int leaf = FindOutermostLeaf(bvh, position);
    uint earlier_marks;
    InterlockedOr(*marks.Locate(leaf), claimed_leaf_mark, earlier_marks);
    if (earlier_marks != 0)
        return;

    for (int child = leaf, node = bvh.parents[leaf]; node >= 0; child = node, node = bvh.parents[node])
    {
        uint side = bvh.nodes[node].GetLeft() == child ? left_child_mark : right_child_mark;
        InterlockedOr(*marks.Locate(node), side, earlier_marks);
        if (earlier_marks != 0)
            return;
    }
}

void ClimbFromMarkedLeaf<Climber : BvhClimber>(BvhData bvh, ArrayView<uint> marks, int position, Climber climber)
{
    int leaf = FindOutermostLeaf(bvh, position);
    uint claim;
    InterlockedExchange(*marks.Locate(leaf), 0u, claim);
    if (claim == 0)
        return;

    climber.WriteLeaf(leaf);
    for (int node = bvh.parents[leaf]; node >= 0; node = bvh.parents[node])
    {
        AllMemoryBarrier();
        bool has_two_marked_children = marks[node] == both_children_marks;
        if (has_two_marked_children)
        {
            Ptr<uint> visits = bvh.visits + (node - bvh.item_count);
            uint earlier_visits;
            InterlockedAdd(*visits, 1u, earlier_visits);
            if (earlier_visits == 0)
                return;
            *visits = 0u;
        }

        marks[node] = 0u;
        AllMemoryBarrier();
        climber.WriteInner(node);
    }
}
