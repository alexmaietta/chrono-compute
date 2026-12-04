// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstdint>
#include <memory>
#include <vector>

#include "chrono_compute/device/memory/allocator.h"
#include "chrono_compute/device/memory/buffer.h"

namespace chrono_compute::device {

class TransientArena {
  public:
    TransientArena(Device& device, Allocator& allocator);

    BufferRange Take(uint64_t bytes, MemoryType memory);

  private:
    struct Chunk {
        std::shared_ptr<const Allocation> allocation;
        MemoryType memory = MemoryType::Device;
        uint64_t used = 0;
    };

    Device& m_device;
    Allocator& m_allocator;
    std::vector<Chunk> m_chunks;
};

} // namespace chrono_compute::device
