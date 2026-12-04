// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/execution/operation.h"

#include <utility>

#include "chrono_compute/device/execution/queue.h"

namespace chrono_compute::device {

bool Operation::Ready() const {
    return !queue || value <= queue->Completed();
}

void Operation::Wait() const {
    if (queue) {
        queue->Wait(value);
    }
}

Download::Download(Operation operation, BufferRange staging)
    : Operation(operation), m_staging(std::move(staging)) {}

util::Span<const std::byte> Download::Bytes() const& {
    Wait();
    return m_staging.HostView();
}

} // namespace chrono_compute::device
