// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/backends/cpu/queue.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <utility>
#include <variant>

namespace chrono_compute::device::backends::cpu {
namespace {

std::byte* HostPointer(const Location& location) {
    return reinterpret_cast<std::byte*>(
        static_cast<uintptr_t>(location.allocation->address + location.offset));
}

void Execute(const CopyCommand& copy) {
    std::memcpy(HostPointer(copy.destination), HostPointer(copy.source), size_t(copy.bytes));
}

void Execute(const FillCommand& fill) {
    std::byte* words = HostPointer(fill.destination);
    for (uint64_t offset = 0; offset < fill.bytes; offset += sizeof(fill.value)) {
        std::memcpy(words + offset, &fill.value, sizeof(fill.value));
    }
}

void Execute(const BarrierCommand&) {}

} // namespace

CpuQueue::CpuQueue() : m_worker([this] { Run(); }) {}

CpuQueue::~CpuQueue() {
    {
        const std::lock_guard<std::mutex> lock(m_mutex);
        m_stopping = true;
    }
    m_changed.notify_all();
    m_worker.join();
}

uint64_t CpuQueue::Submit(CommandList commands, std::vector<QueueValue> waits) {
    uint64_t value = 0;
    {
        const std::lock_guard<std::mutex> lock(m_mutex);
        value = ++m_submitted;
        m_pending.push_back({value, std::move(commands), std::move(waits)});
    }
    m_changed.notify_all();
    return value;
}

uint64_t CpuQueue::Completed() const {
    return m_completed.load(std::memory_order_acquire);
}

void CpuQueue::Wait(uint64_t value) {
    std::unique_lock<std::mutex> lock(m_mutex);
    m_changed.wait(lock, [&] { return Completed() >= value; });
}

void CpuQueue::Run() {
    while (std::optional<Submission> submission = TakeSubmission()) {
        for (const QueueValue& wait : submission->waits) {
            wait.queue.get().Wait(wait.value);
        }
        for (const Command& command : submission->commands) {
            std::visit([](const auto& recorded) { Execute(recorded); }, command);
        }

        const uint64_t value = submission->value;
        submission.reset();
        Finish(value);
    }
}

std::optional<CpuQueue::Submission> CpuQueue::TakeSubmission() {
    std::unique_lock<std::mutex> lock(m_mutex);
    m_changed.wait(lock, [this] { return m_stopping || !m_pending.empty(); });
    if (m_pending.empty()) {
        return std::nullopt;
    }

    Submission submission = std::move(m_pending.front());
    m_pending.pop_front();
    return submission;
}

void CpuQueue::Finish(uint64_t value) {
    {
        const std::lock_guard<std::mutex> lock(m_mutex);
        m_completed.store(value, std::memory_order_release);
    }
    m_changed.notify_all();
}

} // namespace chrono_compute::device::backends::cpu
