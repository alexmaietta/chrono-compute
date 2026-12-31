// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <deque>
#include <memory>

#include "chrono_compute/runtime/backends/IDevice.h"
#include "chrono_compute/runtime/backends/IFence.h"
#include "chrono_compute/runtime/backends/cuda_hip/DriverContext.h"
#include "chrono_compute/runtime/backends/cuda_hip/DriverInterop.h"

namespace chrono_compute {

class DriverCounter {
  public:
    DriverCounter(std::shared_ptr<const DriverContext> context, IDevice& device);
    ~DriverCounter();

    DriverCounter(const DriverCounter&) = delete;
    DriverCounter& operator=(const DriverCounter&) = delete;

    void MakeWait(void* stream, const FenceMark& mark);
    void ReleaseCompleted();

  private:
    struct Update {
        uint64_t value;
        std::shared_ptr<const IFence> source;
        std::unique_ptr<IBuffer> upload;
        std::unique_ptr<ICommandList> commands;
    };

    void Clear();
    void Follow(const FenceMark& mark);
    void WaitForValue(void* stream, uint64_t value) const;

    std::shared_ptr<const DriverContext> m_context;
    IDevice& m_device;
    std::shared_ptr<IBuffer> m_buffer;
    DriverMappedMemory m_memory;
    std::unique_ptr<IQueue> m_queue;
    std::unique_ptr<IFence> m_updated;
    uint64_t m_last_value = 0;
    std::deque<Update> m_updates;
};

}  // namespace chrono_compute
