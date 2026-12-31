// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/device/Buffer.h"
#include "chrono_compute/runtime/device/Stream.h"

namespace chrono_compute::utils {

enum class ScatterPrecision {
    Float,
    Double,
};

struct ScatterCapacity {
    int32_t thread_count;
    int32_t records_per_thread;
};

struct BitRange {
    int32_t begin;
    int32_t end;
};

class ScatterRecords {
  public:
    ScatterRecords(const ScatterCapacity& capacity, const Stream& stream);

    uint64_t GetLogAddress() const;
    void AddToTargets(ScatterPrecision precision, const Stream& stream) const;

  private:
    int32_t CountRecords(const Stream& stream) const;
    BitRange FindTargetBits(const Stream& stream) const;

    int32_t m_capacity;
    Array<uint64_t> m_targets;
    Array<uint64_t> m_values;
    Array<int32_t> m_previous;
    Buffer m_log;
};

}  // namespace chrono_compute::utils
