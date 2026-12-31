// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>

#include "chrono_compute/runtime/backends/cpu/CpuPool.h"

namespace chrono_compute::utils {

struct CpuChunkLimits {
    int64_t smallest_size;
    int64_t largest_count;
};

class CpuChunks {
  public:
    CpuChunks(CpuPool& pool, int64_t item_count, const CpuChunkLimits& limits)
        : m_pool(pool),
          m_item_count(item_count),
          m_count(std::clamp<int64_t>(item_count / limits.smallest_size, 1, limits.largest_count))
    {
    }

    int64_t GetCount() const
    {
        return m_count;
    }

    template <typename Body>
    void ForEach(const Body& body) const
    {
        m_pool.ParallelFor(m_count, [&](int64_t chunk) {
            body(chunk, m_item_count * chunk / m_count, m_item_count * (chunk + 1) / m_count);
        });
    }

  private:
    CpuPool& m_pool;
    int64_t m_item_count;
    int64_t m_count;
};

template <typename T>
class PackedItems {
  public:
    explicit PackedItems(uint64_t address)
        : m_items(reinterpret_cast<T*>(address))
    {
    }

    T& operator[](int64_t index) const
    {
        return m_items[index];
    }

  private:
    T* m_items;
};

template <typename T>
class StridedItems {
  public:
    StridedItems(uint64_t address, int64_t stride)
        : m_bytes(reinterpret_cast<std::byte*>(address)),
          m_stride(stride)
    {
    }

    T& operator[](int64_t index) const
    {
        return *reinterpret_cast<T*>(m_bytes + index * m_stride);
    }

  private:
    std::byte* m_bytes;
    int64_t m_stride;
};

template <typename T, typename Load>
T SumItems(int64_t begin, int64_t end, const Load& load)
{
    constexpr int64_t lane_count = 16;
    T lanes[lane_count] = {};
    int64_t index = begin;
    for (; index + lane_count <= end; index += lane_count)
    {
        for (int64_t lane = 0; lane < lane_count; ++lane)
            lanes[lane] += load(index + lane);
    }
    for (int64_t lane = 0; index + lane < end; ++lane)
        lanes[lane] += load(index + lane);

    for (int64_t width = lane_count / 2; width > 0; width /= 2)
    {
        for (int64_t lane = 0; lane < width; ++lane)
            lanes[lane] += lanes[lane + width];
    }
    return lanes[0];
}

}  // namespace chrono_compute::utils
