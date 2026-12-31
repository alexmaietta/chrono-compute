// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <thread>
#include <vector>

#include "chrono_compute/runtime/backends/cpu/CpuPool.h"
#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/runtime/utils/Scan.h"
#include "chrono_compute/runtime/utils/cpu/CpuItems.h"

namespace chrono_compute::utils {

template <typename T, typename Items>
void ScanRange(
    const Items& source,
    const Items& target,
    int64_t begin,
    int64_t end,
    T running,
    ScanKind kind
)
{
    const bool is_inclusive = kind == ScanKind::Inclusive;
    for (int64_t index = begin; index < end; ++index)
    {
        const T next = running + source[index];
        target[index] = is_inclusive ? next : running;
        running = next;
    }
}

template <typename T>
class ChunkStarts {
  public:
    explicit ChunkStarts(int64_t chunk_count)
        : m_starts(static_cast<size_t>(chunk_count))
    {
        Publish(0, T{});
    }

    T WaitFor(int64_t chunk) const
    {
        const Start& start = m_starts[chunk];
        while (!start.is_known.load(std::memory_order_acquire))
            std::this_thread::yield();
        return start.value;
    }

    void Publish(int64_t chunk, T value)
    {
        Start& start = m_starts[chunk];
        start.value = value;
        start.is_known.store(true, std::memory_order_release);
    }

  private:
    struct Start {
        T value;
        std::atomic<bool> is_known = false;
    };

    std::vector<Start> m_starts;
};

template <typename T, typename Items>
void ScanItems(
    CpuPool& pool,
    const Items& source,
    const Items& target,
    int64_t item_count,
    ScanKind kind
)
{
    constexpr CpuChunkLimits limits = {32768, std::numeric_limits<int32_t>::max()};
    const CpuChunks chunks(pool, item_count, limits);
    const int64_t last_chunk = chunks.GetCount() - 1;

    ChunkStarts<T> starts(chunks.GetCount());
    chunks.ForEach([&](int64_t chunk, int64_t begin, int64_t end) {
        T total = {};
        if (chunk < last_chunk)
            total = SumItems<T>(begin, end, [&](int64_t index) { return source[index]; });

        const T start = starts.WaitFor(chunk);
        if (chunk < last_chunk)
            starts.Publish(chunk + 1, start + total);
        ScanRange<T>(source, target, begin, end, start, kind);
    });
}

template <typename T>
void ScanOnPool(
    CpuPool& pool,
    const ArrayView<T>& source,
    const ArrayView<T>& target,
    ScanKind kind
)
{
    const uint64_t source_address = source.data.address;
    const uint64_t target_address = target.data.address;
    const int64_t item_count = source.shape[0];

    constexpr int32_t packed_stride = sizeof(T);
    const bool is_packed = source.strides[0] == packed_stride && target.strides[0] == packed_stride;
    if (is_packed)
        ScanItems<T>(
            pool, PackedItems<T>(source_address), PackedItems<T>(target_address), item_count, kind
        );
    else
        ScanItems<T>(
            pool,
            StridedItems<T>(source_address, source.strides[0]),
            StridedItems<T>(target_address, target.strides[0]),
            item_count,
            kind
        );
}

}  // namespace chrono_compute::utils
