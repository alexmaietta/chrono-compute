// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <type_traits>
#include <vector>

#include "chrono_compute/device/memory/buffer.h"
#include "chrono_compute/device_export.h"
#include "chrono_compute/util/error.h"
#include "chrono_compute/util/span.h"

namespace chrono_compute::device {

enum class QueueKind : uint32_t { Compute, Copy };

class CommandQueue;

struct CHRONO_COMPUTE_DEVICE_API Operation {
    CommandQueue* queue = nullptr;
    uint64_t value = 0;

    bool Ready() const;
    void Wait() const;
};

class CHRONO_COMPUTE_DEVICE_API Download : public Operation {
  public:
    Download(Operation operation, BufferRange staging);

    util::Span<const std::byte> Bytes() const&;
    util::Span<const std::byte> Bytes() const&& = delete;

    template <class T> std::vector<T> Values() const {
        static_assert(std::is_trivially_copyable_v<T>, "Values copies trivially copyable values");
        const util::Span<const std::byte> bytes = Bytes();
        if (bytes.size() % sizeof(T) != 0) {
            throw util::Error(std::to_string(bytes.size()) + " downloaded bytes aren't a whole " +
                              "number of " + std::to_string(sizeof(T)) + "-byte values");
        }

        std::vector<T> values(bytes.size() / sizeof(T));
        std::copy(bytes.begin(), bytes.end(), reinterpret_cast<std::byte*>(values.data()));
        return values;
    }

  private:
    BufferRange m_staging;
};

} // namespace chrono_compute::device
