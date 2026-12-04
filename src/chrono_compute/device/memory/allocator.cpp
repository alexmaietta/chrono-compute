// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/memory/allocator.h"

#include <utility>

#include "chrono_compute/device/backends/backend.h"

namespace chrono_compute::device {

Allocator::Allocator(backends::BackendDevice& backend) : m_backend(backend) {}

std::shared_ptr<const Allocation> Allocator::Allocate(uint64_t bytes, MemoryType memory) {
    std::shared_ptr<const Allocation> allocation = m_backend.Allocate(bytes, memory);

    ++m_counters->allocations;
    const uint64_t allocated = m_counters->allocatedBytes.fetch_add(bytes) + bytes;
    uint64_t peak = m_counters->peakBytes.load();
    while (allocated > peak && !m_counters->peakBytes.compare_exchange_weak(peak, allocated)) {
    }

    const Allocation* tracked = allocation.get();
    return std::shared_ptr<const Allocation>(tracked, [allocation = std::move(allocation),
                                                       counters = m_counters,
                                                       bytes](const Allocation*) mutable {
        allocation.reset();
        counters->allocatedBytes -= bytes;
    });
}

MemoryStats Allocator::Stats() const {
    MemoryStats stats;
    stats.allocatedBytes = m_counters->allocatedBytes;
    stats.peakBytes = m_counters->peakBytes;
    stats.allocations = m_counters->allocations;
    return stats;
}

} // namespace chrono_compute::device
