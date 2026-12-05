// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <vector>

#include "chrono_compute/device/execution/commands.h"
#include "chrono_compute/device/execution/operation.h"
#include "chrono_compute/device/memory/allocation.h"
#include "chrono_compute/device/memory/buffer.h"
#include "chrono_compute/device/programs/entry_point.h"
#include "chrono_compute/util/span.h"

namespace chrono_compute::device::backends {

class BackendTimeline {
  public:
    virtual ~BackendTimeline();

    virtual uint64_t Completed() const = 0;
    virtual void Wait(uint64_t value) = 0;
};

struct TimelinePoint {
    std::reference_wrapper<BackendTimeline> timeline;
    uint64_t value = 0;
};

class BackendQueue {
  public:
    virtual ~BackendQueue();

    virtual BackendTimeline& Timeline() = 0;
    virtual uint64_t Submit(CommandList commands, std::vector<TimelinePoint> waits) = 0;
};

class BackendKernel {
  public:
    virtual ~BackendKernel();
};

class BackendDevice {
  public:
    virtual ~BackendDevice();

    virtual std::shared_ptr<const Allocation> Allocate(uint64_t bytes, MemoryType memory) = 0;
    virtual std::shared_ptr<const Allocation> Borrow(util::Span<std::byte> memory,
                                                     std::shared_ptr<void> keep) = 0;
    virtual std::unique_ptr<BackendQueue> CreateQueue(QueueKind kind) = 0;
    virtual std::shared_ptr<const BackendKernel> LoadKernel(const EmbeddedCode& code,
                                                            const EntryPointInfo& entry) = 0;
};

} // namespace chrono_compute::device::backends
