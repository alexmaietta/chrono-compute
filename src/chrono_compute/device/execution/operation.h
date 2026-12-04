// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <type_traits>
#include <vector>

#include "chrono_compute/device/memory/buffer.h"
#include "chrono_compute/device/ref.h"
#include "chrono_compute/device_export.h"
#include "chrono_compute/util/error.h"
#include "chrono_compute/util/span.h"

namespace chrono_compute::device {

enum class QueueKind : uint32_t { Compute, Copy };

class CommandQueue;
class Device;

class CHRONO_COMPUTE_DEVICE_API Operation {
  public:
    Operation(const Operation& other);
    Operation(Operation&& other) noexcept;
    Operation& operator=(const Operation& other);
    Operation& operator=(Operation&& other) noexcept;
    ~Operation();

    CommandQueue& Queue() const;
    uint64_t Value() const;
    bool Ready() const;
    void Wait() const;

  private:
    friend class CommandQueue;

    Operation(std::shared_ptr<CommandQueue> queue, uint64_t value);

    Ref<Device> m_device;
    std::shared_ptr<CommandQueue> m_queue;
    uint64_t m_value;
};

class CHRONO_COMPUTE_DEVICE_API Download : public Operation {
  public:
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
    friend class CommandQueue;

    Download(Operation operation, BufferRange staging);

    BufferRange m_staging;
};

} // namespace chrono_compute::device
