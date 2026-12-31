// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/runtime/utils/kernels/KeyedRuns.h"
#include "chrono_compute/runtime/utils/kernels/OrderedKey.slang"

interface IRunFold {
    static uint64_t Combine(uint64_t a, uint64_t b);
}

struct IntegerSum : IRunFold {
    static uint64_t Combine(uint64_t a, uint64_t b)
    {
        return a + b;
    }
}

struct FloatSum : IRunFold {
    static uint64_t Combine(uint64_t a, uint64_t b)
    {
        return uint64_t(asuint(asfloat(uint(a)) + asfloat(uint(b))));
    }
}

struct DoubleSum : IRunFold {
    static uint64_t Combine(uint64_t a, uint64_t b)
    {
        return bit_cast<uint64_t>(bit_cast<double>(a) + bit_cast<double>(b));
    }
}

struct SmallestKey : IRunFold {
    static uint64_t Combine(uint64_t a, uint64_t b)
    {
        return min(a, b);
    }
}

int64_t LocatePartial(KeyedRuns runs, int64_t item, int component)
{
    return item * runs.component_count + component;
}

void FoldItems<Fold : IRunFold>(KeyedRuns runs,
                                Ptr<int> run_indices,
                                ItemLimit items,
                                int stride,
                                int thread_count,
                                int thread)
{
    Ptr<uint64_t> partials = Ptr<uint64_t>(runs.partials);
    int item_count = CountItems(items);
    for (int item = thread; item < item_count; item += thread_count)
    {
        int run = run_indices[item] - 1;
        int offset = item - runs.starts[run];
        bool leads_block = offset % stride == 0 && (offset / stride) % keyed_fold_size == 0;
        if (!leads_block)
            continue;

        for (int follower = 1; follower < keyed_fold_size; ++follower)
        {
            int64_t distance = int64_t(follower) * stride;
            if (offset + distance >= runs.lengths[run])
                break;

            for (int component = 0; component < runs.component_count; ++component)
            {
                int64_t target = LocatePartial(runs, item, component);
                int64_t source = LocatePartial(runs, item + distance, component);
                partials[target] = Fold.Combine(partials[target], partials[source]);
            }
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void ClearLaterLengths(uniform KeyedRuns runs, uniform int thread_count, uint3 thread: SV_DispatchThreadID)
{
    for (int run = int(thread.x); run < runs.capacity; run += thread_count)
    {
        if (run >= *runs.count)
            runs.lengths[run] = 0;
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void MarkRunHeads(uniform KeyedRuns runs,
                  uniform Ptr<int> run_indices,
                  uniform int thread_count,
                  uint3 thread: SV_DispatchThreadID)
{
    for (int run = int(thread.x); run < *runs.count; run += thread_count)
        run_indices[runs.starts[run]] = 1;
}

[shader("compute")]
[numthreads(256, 1, 1)]
void LoadPartials(uniform KeyedRuns runs,
                  uniform ArrayView<uint> values,
                  uniform ItemLimit items,
                  uniform ExtremeFormat format,
                  uniform int folds_keys,
                  uniform int thread_count,
                  uint3 thread: SV_DispatchThreadID)
{
    static const int bits_per_byte = 8;
    Ptr<uint64_t> partials = Ptr<uint64_t>(runs.partials);
    int item_count = CountItems(items);
    for (int item = int(thread.x); item < item_count; item += thread_count)
    {
        uint64_t value = uint64_t(values.Locate(item));
        for (int component = 0; component < runs.component_count; ++component)
        {
            uint64_t bits = format.LoadBits(value + uint64_t(component * (format.bit_count / bits_per_byte)));
            partials[LocatePartial(runs, item, component)] = folds_keys != 0 ? format.MakeKey(bits) : bits;
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void StoreReduced(uniform KeyedRuns runs,
                  uniform ArrayView<uint> reduced,
                  uniform ExtremeFormat format,
                  uniform int folds_keys,
                  uniform int thread_count,
                  uint3 thread: SV_DispatchThreadID)
{
    static const int bits_per_byte = 8;
    Ptr<uint64_t> partials = Ptr<uint64_t>(runs.partials);
    for (int run = int(thread.x); run < *runs.count; run += thread_count)
    {
        uint64_t target = uint64_t(reduced.Locate(run));
        for (int component = 0; component < runs.component_count; ++component)
        {
            uint64_t partial = partials[LocatePartial(runs, runs.starts[run], component)];
            uint64_t bits = folds_keys != 0 ? format.RestoreBits(partial) : partial;
            format.StoreBits(target + uint64_t(component * (format.bit_count / bits_per_byte)), bits);
        }
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void FoldKeyedIntegers(uniform KeyedRuns runs,
                       uniform Ptr<int> run_indices,
                       uniform ItemLimit items,
                       uniform int stride,
                       uniform int thread_count,
                       uint3 thread: SV_DispatchThreadID)
{
    FoldItems<IntegerSum>(runs, run_indices, items, stride, thread_count, int(thread.x));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void FoldKeyedFloats(uniform KeyedRuns runs,
                     uniform Ptr<int> run_indices,
                     uniform ItemLimit items,
                     uniform int stride,
                     uniform int thread_count,
                     uint3 thread: SV_DispatchThreadID)
{
    FoldItems<FloatSum>(runs, run_indices, items, stride, thread_count, int(thread.x));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void FoldKeyedDoubles(uniform KeyedRuns runs,
                      uniform Ptr<int> run_indices,
                      uniform ItemLimit items,
                      uniform int stride,
                      uniform int thread_count,
                      uint3 thread: SV_DispatchThreadID)
{
    FoldItems<DoubleSum>(runs, run_indices, items, stride, thread_count, int(thread.x));
}

[shader("compute")]
[numthreads(256, 1, 1)]
void FoldKeyedExtremes(uniform KeyedRuns runs,
                       uniform Ptr<int> run_indices,
                       uniform ItemLimit items,
                       uniform int stride,
                       uniform int thread_count,
                       uint3 thread: SV_DispatchThreadID)
{
    FoldItems<SmallestKey>(runs, run_indices, items, stride, thread_count, int(thread.x));
}
