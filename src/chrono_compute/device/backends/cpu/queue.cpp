// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/backends/cpu/queue.h"

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <exception>
#include <optional>
#include <string>
#include <utility>
#include <variant>

#include <fmt/format.h>

#include "chrono_compute/device/backends/cpu/kernel.h"
#include "chrono_compute/util/error.h"

namespace chrono_compute::device::backends::cpu {
namespace {

std::byte* HostPointer(const Location& location) {
    return reinterpret_cast<std::byte*>(
        static_cast<uintptr_t>(location.allocation.get().address + location.offset));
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

void Execute(LaunchCommand& launch) {
    static_cast<const CpuKernel&>(launch.kernel.get()).Run(launch.groups, launch.params.data());
}

void Execute(const BarrierCommand&) {}

void Execute(const GraphCommand& graph);

void Replay(const LaunchCommand& launch) {
    LaunchCommand replayed = launch;
    Execute(replayed);
}

template <class C> void Replay(const C& command) {
    Execute(command);
}

void Execute(const GraphCommand& graph) {
    for (const Command& command : graph.graph.get().commands) {
        std::visit([](const auto& recorded) { Replay(recorded); }, command);
    }
}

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

BackendTimeline& CpuQueue::Timeline() {
    return *this;
}

uint64_t CpuQueue::Submit(CommandList commands, std::vector<TimelinePoint> waits) {
    uint64_t value = 0;
    {
        const std::lock_guard<std::mutex> lock(m_mutex);
        ThrowIfFailed();
        value = ++m_submitted;
        m_pending.push_back({value, std::move(commands), std::move(waits)});
    }
    m_changed.notify_all();
    return value;
}

uint64_t CpuQueue::Completed() const {
    ThrowIfFailed();
    return m_completed.load(std::memory_order_acquire);
}

void CpuQueue::Wait(uint64_t value) {
    std::unique_lock<std::mutex> lock(m_mutex);
    while (Completed() < value) {
        if (Runnable()) {
            RunFront(lock);
        } else {
            m_changed.wait(lock);
        }
    }
}

void CpuQueue::Run() {
    std::unique_lock<std::mutex> lock(m_mutex);
    for (;;) {
        m_changed.wait(lock, [this] { return m_stopping || Runnable(); });
        if (!Runnable()) {
            return;
        }
        RunFront(lock);
    }
}

bool CpuQueue::Runnable() const {
    return !m_executing && !m_pending.empty();
}

void CpuQueue::RunFront(std::unique_lock<std::mutex>& lock) {
    Submission submission = std::move(m_pending.front());
    m_pending.pop_front();
    m_executing = true;
    lock.unlock();

    std::optional<std::string> failure;
    try {
        RunSubmission(submission);
    } catch (const util::DeviceLostError& error) {
        failure = error.what();
    } catch (const std::exception& error) {
        failure =
            fmt::format("submission {} of a CPU queue failed: {}", submission.value, error.what());
    }
    const uint64_t value = submission.value;
    submission = {};

    lock.lock();
    m_executing = false;
    if (failure) {
        m_failure = std::move(*failure);
        m_failed.store(true, std::memory_order_release);
        m_pending.clear();
    } else {
        m_completed.store(value, std::memory_order_release);
    }
    m_changed.notify_all();
}

void CpuQueue::RunSubmission(Submission& submission) {
    for (const TimelinePoint& wait : submission.waits) {
        wait.timeline.get().Wait(wait.value);
    }
    for (Command& command : submission.commands) {
        std::visit([](auto& recorded) { Execute(recorded); }, command);
    }
}

void CpuQueue::ThrowIfFailed() const {
    if (m_failed.load(std::memory_order_acquire)) {
        throw util::DeviceLostError(m_failure);
    }
}

} // namespace chrono_compute::device::backends::cpu
