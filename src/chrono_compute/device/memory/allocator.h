// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <atomic>
#include <cstdint>
#include <memory>

#include "chrono_compute/device/memory/allocation.h"
#include "chrono_compute/device/memory/buffer.h"

namespace chrono_compute::device {

namespace backends {
class BackendDevice;
} // namespace backends

class Allocator {
  public:
    explicit Allocator(backends::BackendDevice& backend);

    std::shared_ptr<const Allocation> Allocate(uint64_t bytes, MemoryType memory);

    MemoryStats Stats() const;

  private:
    struct Counters {
        std::atomic<uint64_t> allocatedBytes{0};
        std::atomic<uint64_t> peakBytes{0};
        std::atomic<uint64_t> allocations{0};
    };

    backends::BackendDevice& m_backend;
    std::shared_ptr<Counters> m_counters = std::make_shared<Counters>();
};

} // namespace chrono_compute::device
