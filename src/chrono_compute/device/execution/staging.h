// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "chrono_compute/device/execution/commands.h"
#include "chrono_compute/device/memory/allocator.h"

namespace chrono_compute::device {

struct QueueProgress {
    uint64_t pending = 0;
    uint64_t completed = 0;
};

class StagingRing {
  public:
    StagingRing(Device& device, Allocator& allocator, MemoryType memory, std::string label);

    BufferRange Take(uint64_t bytes, const QueueProgress& progress);

  private:
    struct Chunk {
        std::shared_ptr<const Allocation> allocation;
        uint64_t used = 0;
        uint64_t lastUse = 0;
    };

    Device& m_device;
    Allocator& m_allocator;
    MemoryType m_memory;
    std::string m_label;
    std::vector<Chunk> m_chunks;
};

} // namespace chrono_compute::device
