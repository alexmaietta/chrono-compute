// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>

#include "chrono_compute/device/adapter.h"
#include "chrono_compute/device/memory/allocation.h"
#include "chrono_compute/device/memory/pool.h"
#include "chrono_compute/util/span.h"

namespace chrono_compute::device {

namespace backends {
class BackendDevice;
} // namespace backends

struct BorrowedMemory {
    std::shared_ptr<const Allocation> storage;
    uint64_t offset = 0;
};

class AddressMap {
  public:
    void Add(uint64_t start, uint64_t bytes, const std::shared_ptr<const Allocation>& allocation);
    void Remove(uint64_t start, const Allocation& allocation);
    std::shared_ptr<const Allocation> Find(uint64_t start, uint64_t bytes) const;

  private:
    struct Entry {
        uint64_t end = 0;
        const Allocation* identity = nullptr;
        std::weak_ptr<const Allocation> allocation;
    };

    std::multimap<uint64_t, Entry> m_entries;
    uint64_t m_longest = 0;
};

class Allocator {
  public:
    Allocator(backends::BackendDevice& backend, AddressSpace space);

    std::shared_ptr<const Allocation> Allocate(uint64_t bytes, MemoryType memory);
    BorrowedMemory Borrow(util::Span<std::byte> memory, std::shared_ptr<void> keep);

    std::shared_ptr<const Allocation> Find(uint64_t address) const;
    MemoryStats Stats() const;

  private:
    struct Ledger {
        std::atomic<uint64_t> allocatedBytes{0};
        std::atomic<uint64_t> reservedBytes{0};
        std::atomic<uint64_t> peakBytes{0};
        std::atomic<uint64_t> allocations{0};
        mutable std::mutex mutex;
        AddressMap devices;
        AddressMap hosts;
    };

    struct Counted {
        uint64_t allocatedBytes = 0;
        uint64_t reservedBytes = 0;
    };

    std::optional<BorrowedMemory> FindOwner(util::Span<std::byte> memory) const;
    void Count(Counted counted);
    std::shared_ptr<const Allocation> Track(std::shared_ptr<const Allocation> allocation,
                                            Counted counted);

    backends::BackendDevice& m_backend;
    AddressSpace m_space;
    Pool m_pool;
    std::shared_ptr<Ledger> m_ledger = std::make_shared<Ledger>();
};

} // namespace chrono_compute::device
