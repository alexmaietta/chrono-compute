// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/memory/allocator.h"

#include <algorithm>
#include <cstdint>
#include <utility>

#include "chrono_compute/device/backends/backend.h"
#include "chrono_compute/device/memory/alignment.h"

namespace chrono_compute::device {
namespace {

constexpr uint64_t kWordBytes = 4;

} // namespace

Allocator::Allocator(backends::BackendDevice& backend, AddressSpace space)
    : m_backend(backend), m_space(space), m_pool(backend) {}

std::shared_ptr<const Allocation> Allocator::Allocate(uint64_t bytes, MemoryType memory) {
    const bool pooled = bytes < kPooledBytesLimit;
    std::shared_ptr<const Allocation> allocation =
        pooled ? m_pool.Allocate(bytes, memory)
               : m_backend.Allocate(RoundUp(bytes, kWordBytes), memory);

    const Counted counted{bytes, pooled ? 0 : allocation->bytes};
    Count(counted);
    return Track(std::move(allocation), counted);
}

BorrowedMemory Allocator::Borrow(util::Span<std::byte> memory, std::shared_ptr<void> keep) {
    if (std::optional<BorrowedMemory> owned = FindOwner(memory)) {
        return std::move(*owned);
    }
    return {Track(m_backend.Borrow(memory, std::move(keep)), {}), 0};
}

std::shared_ptr<const Allocation> Allocator::Find(uint64_t address) const {
    const std::lock_guard<std::mutex> lock(m_ledger->mutex);
    return m_ledger->devices.Find(address, 0);
}

MemoryStats Allocator::Stats() const {
    MemoryStats stats;
    stats.allocatedBytes = m_ledger->allocatedBytes;
    stats.peakBytes = m_ledger->peakBytes;
    stats.allocations = m_ledger->allocations;
    stats.reservedBytes = m_ledger->reservedBytes + m_pool.ReservedBytes();
    return stats;
}

std::optional<BorrowedMemory> Allocator::FindOwner(util::Span<std::byte> memory) const {
    const auto start = uint64_t(reinterpret_cast<uintptr_t>(memory.data()));
    const std::lock_guard<std::mutex> lock(m_ledger->mutex);
    if (std::shared_ptr<const Allocation> hosting = m_ledger->hosts.Find(start, memory.size())) {
        const auto hostStart = uint64_t(reinterpret_cast<uintptr_t>(hosting->host.data()));
        return BorrowedMemory{std::move(hosting), start - hostStart};
    }

    if (m_space != AddressSpace::Host) {
        return std::nullopt;
    }
    if (std::shared_ptr<const Allocation> holding = m_ledger->devices.Find(start, memory.size())) {
        const uint64_t offset = start - holding->address;
        return BorrowedMemory{std::move(holding), offset};
    }
    return std::nullopt;
}

void Allocator::Count(Counted counted) {
    ++m_ledger->allocations;
    m_ledger->reservedBytes += counted.reservedBytes;
    const uint64_t allocated =
        m_ledger->allocatedBytes.fetch_add(counted.allocatedBytes) + counted.allocatedBytes;
    uint64_t peak = m_ledger->peakBytes.load();
    while (allocated > peak && !m_ledger->peakBytes.compare_exchange_weak(peak, allocated)) {
    }
}

std::shared_ptr<const Allocation> Allocator::Track(std::shared_ptr<const Allocation> allocation,
                                                   Counted counted) {
    const Allocation* tracked = allocation.get();
    const uint64_t address = tracked->address;
    const auto hostStart = uint64_t(reinterpret_cast<uintptr_t>(tracked->host.data()));
    std::shared_ptr<const Allocation> shared(tracked, [allocation = std::move(allocation),
                                                       ledger = m_ledger, address, hostStart,
                                                       counted](const Allocation* gone) mutable {
        {
            const std::lock_guard<std::mutex> lock(ledger->mutex);
            ledger->devices.Remove(address, *gone);
            ledger->hosts.Remove(hostStart, *gone);
        }
        allocation.reset();
        ledger->allocatedBytes -= counted.allocatedBytes;
        ledger->reservedBytes -= counted.reservedBytes;
    });

    const std::lock_guard<std::mutex> lock(m_ledger->mutex);
    m_ledger->devices.Add(address, tracked->bytes, shared);
    if (!tracked->host.empty()) {
        m_ledger->hosts.Add(hostStart, tracked->host.size(), shared);
    }
    return shared;
}

void AddressMap::Add(uint64_t start, uint64_t bytes,
                     const std::shared_ptr<const Allocation>& allocation) {
    m_entries.emplace(start, Entry{start + bytes, allocation.get(), allocation});
    m_longest = std::max(m_longest, bytes);
}

void AddressMap::Remove(uint64_t start, const Allocation& allocation) {
    const auto [first, last] = m_entries.equal_range(start);
    const auto found = std::find_if(
        first, last, [&](const auto& entry) { return entry.second.identity == &allocation; });
    if (found != last) {
        m_entries.erase(found);
    }
}

std::shared_ptr<const Allocation> AddressMap::Find(uint64_t start, uint64_t bytes) const {
    const uint64_t end = start + bytes;
    for (auto entry = m_entries.upper_bound(start); entry != m_entries.begin();) {
        --entry;
        if (entry->first + m_longest < end) {
            break;
        }
        if (entry->second.end >= end) {
            if (std::shared_ptr<const Allocation> live = entry->second.allocation.lock()) {
                return live;
            }
        }
    }
    return nullptr;
}

} // namespace chrono_compute::device
