// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/execution/operation.h"

#include <utility>

#include "chrono_compute/device/device.h"
#include "chrono_compute/device/execution/queue.h"

namespace chrono_compute::device {

Operation::Operation(std::shared_ptr<CommandQueue> queue, uint64_t value)
    : m_device(&queue->GetDevice()), m_queue(std::move(queue)), m_value(value) {}

Operation::Operation(const Operation& other) = default;
Operation::Operation(Operation&& other) noexcept = default;
Operation& Operation::operator=(const Operation& other) = default;
Operation& Operation::operator=(Operation&& other) noexcept = default;
Operation::~Operation() = default;

CommandQueue& Operation::Queue() const {
    return *m_queue;
}

uint64_t Operation::Value() const {
    return m_value;
}

bool Operation::Ready() const {
    return m_value <= m_queue->Completed();
}

void Operation::Wait() const {
    m_queue->Wait(m_value);
}

Download::Download(Operation operation, BufferRange staging)
    : Operation(std::move(operation)), m_staging(std::move(staging)) {}

util::Span<const std::byte> Download::Bytes() const& {
    Wait();
    return m_staging.HostView();
}

} // namespace chrono_compute::device
