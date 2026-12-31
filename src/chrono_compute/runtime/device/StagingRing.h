// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <memory>
#include <optional>

#include "chrono_compute/runtime/backends/IBuffer.h"
#include "chrono_compute/runtime/device/InternalMemory.h"

namespace chrono_compute {

class StagingRing {
  public:
    StagingRing(InternalMemory& memory, size_t capacity);

    size_t GetCapacity() const;
    const IBuffer& GetBuffer() const;

    std::optional<size_t> Allocate(size_t size, uint64_t release_value);
    void Release(uint64_t completed_value);
    void Write(size_t offset, const void* data, size_t size);

  private:
    struct Region {
        size_t begin;
        size_t end;
        uint64_t release_value;
    };

    std::optional<size_t> FindSpace(size_t size) const;

    std::shared_ptr<IBuffer> m_buffer;
    size_t m_head = 0;
    std::deque<Region> m_regions;
};

}  // namespace chrono_compute
