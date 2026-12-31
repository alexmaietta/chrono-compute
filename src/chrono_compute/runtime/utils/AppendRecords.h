// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/device/Buffer.h"
#include "chrono_compute/runtime/device/Stream.h"

namespace chrono_compute::utils {

class AppendRecords {
  public:
    AppendRecords(const AnyArray& array, int32_t thread_count, const Stream& stream);

    uint64_t GetLogAddress() const;
    void MoveToArray(uint64_t kernel_hash, const Stream& stream) const;

  private:
    int32_t CountItems(const Stream& stream) const;
    Array<int32_t> OrderByThread(int32_t record_count, const Stream& stream) const;

    AnyArray m_array;
    int32_t m_thread_count;
    int32_t m_capacity;
    Buffer m_items;
    Array<uint32_t> m_threads;
    Buffer m_log;
};

}  // namespace chrono_compute::utils
