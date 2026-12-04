// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/memory/allocator.h"

#include <iterator>
#include <utility>

#include "chrono_compute/device/backends/backend.h"
#include "chrono_compute/device/device.h"
#include "chrono_compute/device/memory/alignment.h"

namespace chrono_compute::device {
namespace {

constexpr uint64_t kWordBytes = 4;

} // namespace

Allocator::Allocator(backends::BackendDevice& backend) : m_backend(backend), m_pool(backend) {}

std::shared_ptr<const Allocation> Allocator::Allocate(uint64_t bytes, MemoryType memory) {
    const bool pooled = bytes < kPooledBytesLimit;
    std::shared_ptr<const Allocation> allocation =
        pooled ? m_pool.Allocate(bytes, memory)
               : m_backend.Allocate(RoundUp(bytes, kWordBytes), memory);

    const Counted counted{bytes, pooled ? 0 : allocation->bytes};
    Count(counted);
    return Track(std::move(allocation), counted);
}

Ref<Buffer> Allocator::Borrow(Device& device, util::Span<std::byte> memory,
                              std::shared_ptr<void> keep, std::string label) {
    std::shared_ptr<const Allocation> borrowed = m_backend.Borrow(memory, std::move(keep));
    std::shared_ptr<const Allocation> owner = Find(borrowed->address);
    const bool aliasesOwner = owner && borrowed->bytes > 0 &&
                              borrowed->address + borrowed->bytes <= owner->address + owner->bytes;
    const uint64_t offset = aliasesOwner ? borrowed->address - owner->address : 0;
    std::shared_ptr<const Allocation> storage =
        aliasesOwner ? std::move(owner) : Track(std::move(borrowed), {});

    const MemoryType type = storage->host.empty() ? MemoryType::Device : MemoryType::Shared;
    return MakeRef<Buffer>(Ref<Device>(&device), BufferDesc{memory.size(), type, std::move(label)},
                           std::move(storage), offset);
}

std::shared_ptr<const Allocation> Allocator::Find(uint64_t address) const {
    const std::lock_guard<std::mutex> lock(m_ledger->mutex);
    auto after = m_ledger->live.upper_bound(address);
    if (after == m_ledger->live.begin()) {
        return nullptr;
    }

    std::shared_ptr<const Allocation> allocation = std::prev(after)->second.lock();
    const bool inside = allocation && address <= allocation->address + allocation->bytes;
    return inside ? allocation : nullptr;
}

MemoryStats Allocator::Stats() const {
    MemoryStats stats;
    stats.allocatedBytes = m_ledger->allocatedBytes;
    stats.peakBytes = m_ledger->peakBytes;
    stats.allocations = m_ledger->allocations;
    stats.reservedBytes = m_ledger->reservedBytes + m_pool.ReservedBytes();
    return stats;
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
    std::shared_ptr<const Allocation> shared(tracked, [allocation = std::move(allocation),
                                                       ledger = m_ledger, address,
                                                       counted](const Allocation*) mutable {
        {
            const std::lock_guard<std::mutex> lock(ledger->mutex);
            const auto found = ledger->live.find(address);
            if (found != ledger->live.end() && found->second.expired()) {
                ledger->live.erase(found);
            }
        }
        allocation.reset();
        ledger->allocatedBytes -= counted.allocatedBytes;
        ledger->reservedBytes -= counted.reservedBytes;
    });

    const std::lock_guard<std::mutex> lock(m_ledger->mutex);
    m_ledger->live[address] = shared;
    return shared;
}

} // namespace chrono_compute::device
