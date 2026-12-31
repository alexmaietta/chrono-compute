// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/atomics/Atomics.slang"
#include "chrono_compute/runtime/atomics/ScatterLog.h"
#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/runtime/utils/Search.slang"
#include "chrono_compute/runtime/utils/kernels/ScatterRuns.h"

using namespace chrono_compute::utils;

void AddItems<T : IAtomicElement>(ArrayView<T> values,
                                  ArrayView<int> indices,
                                  ArrayView<T> targets,
                                  int component_count,
                                  int thread_count,
                                  int thread)
{
    for (int item = thread; item < Length(indices); item += thread_count)
    {
        int index = indices[item];
        bool is_inside = index >= 0 && index < Length(targets);
        if (!is_inside)
            continue;

        Ptr<T> value = values.Locate(item);
        Ptr<T> target = targets.Locate(index);
        for (int component = 0; component < component_count; ++component)
            AtomicAdd(target + component, value[component]);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void AddFloatItems(uniform ArrayView<float> values,
                   uniform ArrayView<int> indices,
                   uniform ArrayView<float> targets,
                   uniform int component_count,
                   uniform int thread_count,
                   uint3 thread: SV_DispatchThreadID)
{
    AddItems<float>(values, indices, targets, component_count, thread_count, int(thread.x));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void AddDoubleItems(uniform ArrayView<double> values,
                    uniform ArrayView<int> indices,
                    uniform ArrayView<double> targets,
                    uniform int component_count,
                    uniform int thread_count,
                    uint3 thread: SV_DispatchThreadID)
{
    AddItems<double>(values, indices, targets, component_count, thread_count, int(thread.x));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void WriteScatterKeys(uniform ArrayView<int> indices,
                      uniform int target_count,
                      uniform Ptr<uint64_t> keys,
                      uniform Ptr<int> order,
                      uniform int thread_count,
                      uint3 thread: SV_DispatchThreadID)
{
    for (int item = int(thread.x); item < Length(indices); item += thread_count)
    {
        int index = indices[item];
        bool is_inside = index >= 0 && index < target_count;
        keys[item] = uint64_t(is_inside ? index : target_count);
        order[item] = item;
    }
}

void GatherItems<T : __BuiltinFloatingPointType>(ScatterRuns runs, ArrayView<T> values, Ptr<int> order, int thread)
{
    Ptr<T> sums = Ptr<T>(runs.sums);
    for (int item = thread; item < runs.item_count; item += runs.thread_count)
    {
        Ptr<T> value = values.Locate(order[item]);
        for (int component = 0; component < runs.component_count; ++component)
            sums[int64_t(item) * runs.component_count + component] = value[component];
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void MeasureRunOffsets(uniform ScatterRuns runs, uint3 thread: SV_DispatchThreadID)
{
    ArrayView<uint64_t> keys;
    keys.data = runs.keys;
    keys.shape[0] = runs.item_count;
    keys.strides[0] = int(sizeof(uint64_t));

    for (int item = int(thread.x); item < runs.item_count; item += runs.thread_count)
        runs.run_offsets[item] = item - LowerBound<uint64_t>(keys, 0, item, runs.keys[item]);
}

void FoldRuns<T : __BuiltinFloatingPointType>(ScatterRuns runs, int stride, int thread)
{
    Ptr<T> sums = Ptr<T>(runs.sums);
    for (int item = thread; item < runs.item_count; item += runs.thread_count)
    {
        bool leads_block = (runs.run_offsets[item] / stride) % scatter_fold_size == 0 &&
                           runs.run_offsets[item] % stride == 0;
        if (!leads_block)
            continue;

        for (int follower = 1; follower < scatter_fold_size; ++follower)
        {
            int64_t source = int64_t(item) + int64_t(follower) * stride;
            if (source >= runs.item_count || runs.keys[source] != runs.keys[item])
                break;

            for (int component = 0; component < runs.component_count; ++component)
            {
                int64_t target = int64_t(item) * runs.component_count + component;
                sums[target] = sums[target] + sums[source * runs.component_count + component];
            }
        }
    }
}

void AddRuns<T : __BuiltinFloatingPointType>(ScatterRuns runs, ArrayView<T> targets, int thread)
{
    Ptr<T> sums = Ptr<T>(runs.sums);
    for (int item = thread; item < runs.item_count; item += runs.thread_count)
    {
        bool is_skipped = runs.run_offsets[item] != 0 || runs.keys[item] >= uint64_t(Length(targets));
        if (is_skipped)
            continue;

        Ptr<T> target = targets.Locate(int(runs.keys[item]));
        for (int component = 0; component < runs.component_count; ++component)
            target[component] = target[component] + sums[int64_t(item) * runs.component_count + component];
    }
}

[shader("compute")]
[numthreads(1, 1, 1)]
void OpenScatterLog(uniform Ptr<ScatterLog> log, uniform ScatterLog opened)
{
    *log = opened;
}

void MergeBits(Ptr<uint> merged, uint bits)
{
    bool adds_bits = (bits & ~*merged) != 0;
    if (adds_bits)
        InterlockedOr(*merged, bits);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void ListLogRecords(uniform Ptr<ScatterLog> log,
                    uniform Ptr<uint64_t> targets,
                    uniform Ptr<uint64_t> value_keys,
                    uniform int item_count,
                    uniform int thread_count,
                    uint3 thread: SV_DispatchThreadID)
{
    uint64_t varying = 0;
    for (int item = int(thread.x); item < item_count; item += thread_count)
    {
        bool is_recorded = uint(item) < log.record_count;
        uint64_t value = is_recorded ? log.values[item] : 0;
        targets[item] = is_recorded ? log.targets[item] : ~uint64_t(0);
        value_keys[item] = (uint64_t(reversebits(uint(value))) << 32) | reversebits(uint(value >> 32));
        varying |= targets[item] ^ log.targets[0];
    }
    MergeBits(&log.varying_target_bits[0], uint(varying));
    MergeBits(&log.varying_target_bits[1], uint(varying >> 32));
}

uint64_t RestoreValue(uint64_t key)
{
    return (uint64_t(reversebits(uint(key))) << 32) | reversebits(uint(key >> 32));
}

bool AddsDouble(uint64_t target)
{
    return (target & scatter_double_tag) != 0;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void UnpackFloatRecords(uniform ScatterRuns runs, uniform Ptr<uint64_t> value_keys, uint3 thread: SV_DispatchThreadID)
{
    for (int item = int(thread.x); item < runs.item_count; item += runs.thread_count)
        Ptr<float>(runs.sums)[item] = asfloat(uint(RestoreValue(value_keys[item])));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void UnpackDoubleRecords(uniform ScatterRuns runs, uniform Ptr<uint64_t> value_keys, uint3 thread: SV_DispatchThreadID)
{
    for (int item = int(thread.x); item < runs.item_count; item += runs.thread_count)
    {
        uint64_t value = RestoreValue(value_keys[item]);
        Ptr<double>(runs.sums)[item] = AddsDouble(runs.keys[item]) ? bit_cast<double>(value)
                                                                  : double(asfloat(uint(value)));
    }
}

bool LeadsRecordRun(ScatterRuns runs, int item)
{
    return runs.run_offsets[item] == 0 && runs.keys[item] != ~uint64_t(0);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void AddFloatRecords(uniform ScatterRuns runs, uint3 thread: SV_DispatchThreadID)
{
    for (int item = int(thread.x); item < runs.item_count; item += runs.thread_count)
    {
        if (!LeadsRecordRun(runs, item))
            continue;

        Ptr<float> target = Ptr<float>(runs.keys[item]);
        *target = *target + Ptr<float>(runs.sums)[item];
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void AddDoubleRecords(uniform ScatterRuns runs, uint3 thread: SV_DispatchThreadID)
{
    for (int item = int(thread.x); item < runs.item_count; item += runs.thread_count)
    {
        if (!LeadsRecordRun(runs, item))
            continue;

        double sum = Ptr<double>(runs.sums)[item];
        uint64_t address = runs.keys[item] & ~scatter_double_tag;
        if (AddsDouble(runs.keys[item]))
            *Ptr<double>(address) = *Ptr<double>(address) + sum;
        else
            *Ptr<float>(address) = float(double(*Ptr<float>(address)) + sum);
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void GatherFloatItems(uniform ScatterRuns runs,
                      uniform ArrayView<float> values,
                      uniform Ptr<int> order,
                      uint3 thread: SV_DispatchThreadID)
{
    GatherItems<float>(runs, values, order, int(thread.x));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void GatherDoubleItems(uniform ScatterRuns runs,
                       uniform ArrayView<double> values,
                       uniform Ptr<int> order,
                       uint3 thread: SV_DispatchThreadID)
{
    GatherItems<double>(runs, values, order, int(thread.x));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void FoldFloatRuns(uniform ScatterRuns runs, uniform int stride, uint3 thread: SV_DispatchThreadID)
{
    FoldRuns<float>(runs, stride, int(thread.x));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void FoldDoubleRuns(uniform ScatterRuns runs, uniform int stride, uint3 thread: SV_DispatchThreadID)
{
    FoldRuns<double>(runs, stride, int(thread.x));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void AddFloatRuns(uniform ScatterRuns runs, uniform ArrayView<float> targets, uint3 thread: SV_DispatchThreadID)
{
    AddRuns<float>(runs, targets, int(thread.x));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void AddDoubleRuns(uniform ScatterRuns runs, uniform ArrayView<double> targets, uint3 thread: SV_DispatchThreadID)
{
    AddRuns<double>(runs, targets, int(thread.x));
}
