// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <atomic>
#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string>

#include "chrono_compute/device/memory/allocation.h"
#include "chrono_compute/device/memory/block_pool.h"
#include "chrono_compute/device/memory/buffer.h"
#include "chrono_compute/util/span.h"

namespace chrono_compute::device {

namespace backends {
class BackendDevice;
} // namespace backends

class Allocator {
  public:
    explicit Allocator(backends::BackendDevice& backend);

    std::shared_ptr<const Allocation> Allocate(uint64_t bytes, MemoryType memory);
    Ref<Buffer> Borrow(Device& device, util::Span<std::byte> memory, std::shared_ptr<void> keep,
                       std::string label);

    std::shared_ptr<const Allocation> Find(uint64_t address) const;
    MemoryStats Stats() const;

  private:
    struct Ledger {
        std::atomic<uint64_t> allocatedBytes{0};
        std::atomic<uint64_t> reservedBytes{0};
        std::atomic<uint64_t> peakBytes{0};
        std::atomic<uint64_t> allocations{0};
        mutable std::mutex mutex;
        std::map<uint64_t, std::weak_ptr<const Allocation>> live;
    };

    struct Counted {
        uint64_t allocatedBytes = 0;
        uint64_t reservedBytes = 0;
    };

    void Count(Counted counted);
    std::shared_ptr<const Allocation> Track(std::shared_ptr<const Allocation> allocation,
                                            Counted counted);

    backends::BackendDevice& m_backend;
    BlockPool m_pool;
    std::shared_ptr<Ledger> m_ledger = std::make_shared<Ledger>();
};

} // namespace chrono_compute::device
