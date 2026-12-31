// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>

#include "chrono_compute/runtime/backends/IFence.h"

namespace chrono_compute {

class ICommandList;

enum class QueueKind { Compute, Copy, Graphics };

enum class QueueAccess { Shared, Exclusive };

struct QueueDesc {
    QueueKind kind;
    int priority;
    QueueAccess access;
};

class IQueue {
  public:
    virtual ~IQueue() = default;

    virtual QueueKind GetKind() const = 0;
    virtual int GetPriority() const = 0;
    virtual QueueAccess GetAccess() const = 0;

    virtual void Wait(const IFence& fence, uint64_t value) = 0;
    virtual void Submit(ICommandList& commands, IFence& fence, uint64_t signal_value) = 0;
};

}  // namespace chrono_compute
