// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstdint>
#include <functional>
#include <map>
#include <unordered_map>

#include "chrono_compute/device/memory/resource.h"
#include "chrono_compute/util/span.h"

namespace chrono_compute::device {

enum class AccessMode : uint32_t { Read, Write };

struct Access {
    std::reference_wrapper<const Resource> resource;
    uint64_t offset = 0;
    uint64_t bytes = 0;
    AccessMode mode = AccessMode::Read;
};

class HazardTracker {
  public:
    bool Conflicts(util::Span<const Access> accesses) const;
    void Add(util::Span<const Access> accesses);
    void Clear();

  private:
    class ByteRanges {
      public:
        bool Overlaps(uint64_t begin, uint64_t end) const;
        void Add(uint64_t begin, uint64_t end);

      private:
        std::map<uint64_t, uint64_t> m_ends;
    };

    struct Touched {
        ByteRanges reads;
        ByteRanges writes;
    };

    bool Conflicts(const Access& access) const;

    std::unordered_map<const Resource*, Touched> m_touched;
};

} // namespace chrono_compute::device
