// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstdint>
#include <memory>

#include "chrono_compute/device/memory/allocation.h"
#include "chrono_compute/device/memory/buffer.h"

namespace chrono_compute::device {

namespace backends {
class BackendDevice;
} // namespace backends

constexpr uint64_t kPooledBytesLimit = uint64_t(1) << 20;

struct PooledBlocks;

class BlockPool {
  public:
    explicit BlockPool(backends::BackendDevice& backend);

    std::shared_ptr<const Allocation> Allocate(uint64_t bytes, MemoryType memory);

    uint64_t ReservedBytes() const;

  private:
    backends::BackendDevice& m_backend;
    std::shared_ptr<PooledBlocks> m_blocks;
};

} // namespace chrono_compute::device
