// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/execution/queue.h"

#include <algorithm>
#include <deque>
#include <functional>
#include <initializer_list>
#include <mutex>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "chrono_compute/device/backends/backend.h"
#include "chrono_compute/device/device.h"
#include "chrono_compute/device/execution/commands.h"
#include "chrono_compute/device/execution/hazards.h"
#include "chrono_compute/device/execution/staging.h"
#include "chrono_compute/device/execution/traffic.h"
#include "chrono_compute/util/error.h"

namespace chrono_compute::device {
namespace {

struct Completion {
    uint64_t value = 0;
    std::function<void()> run;
};

Location Locate(const BufferRange& range) {
    const Buffer& buffer = range.GetBuffer();
    return {buffer.Storage(), buffer.StorageOffset() + range.Offset()};
}

} // namespace

struct CommandQueue::State {
    State(std::unique_ptr<backends::BackendQueue> queue, Allocator& allocator,
          TrafficCounters& counters)
        : backend(std::move(queue)), traffic(counters), uploads(allocator, MemoryType::Upload),
          scratch(allocator, MemoryType::Device), readbacks(allocator, MemoryType::Readback) {}

    void Record(Command command, std::initializer_list<Access> accesses) {
        if (hazards.Conflicts(accesses)) {
            open.push_back(BarrierCommand{});
            hazards.Clear();
            ++traffic.barriers;
        }
        hazards.Add(accesses);
        open.push_back(std::move(command));
    }

    void RecordCopy(const Location& destination, const Location& source, uint64_t bytes) {
        Record(
            CopyCommand{destination, source, bytes},
            {Access{source.allocation.get(), source.offset, bytes, AccessMode::Read},
             Access{destination.allocation.get(), destination.offset, bytes, AccessMode::Write}});
    }

    uint64_t StageRead(const Location& source, util::Span<std::byte> destination) {
        const Location staged = readbacks.Take(destination.size(), Progress());
        RecordCopy(staged, source, destination.size());
        traffic.downloadedBytes += destination.size();

        const uint64_t value = Pending();
        completions.push_back({value, [staged, destination] {
                                   const util::Span<const std::byte> host =
                                       staged.allocation->host.subspan(staged.offset,
                                                                       destination.size());
                                   std::copy(host.begin(), host.end(), destination.begin());
                               }});
        return value;
    }

    QueueProgress Progress() const {
        return {submitted + 1, backend->Completed()};
    }

    uint64_t Pending() const {
        const bool idle = open.empty() && waits.empty();
        return idle ? submitted : submitted + 1;
    }

    uint64_t Submit() {
        if (open.empty() && waits.empty()) {
            return submitted;
        }

        submitted = backend->Submit(std::exchange(open, {}), std::exchange(waits, {}));
        hazards.Clear();
        Drain(backend->Completed());
        return submitted;
    }

    void Drain(uint64_t completed) {
        while (!completions.empty() && completions.front().value <= completed) {
            completions.front().run();
            completions.pop_front();
        }
    }

    std::unique_ptr<backends::BackendQueue> backend;
    TrafficCounters& traffic;
    StagingRing uploads;
    StagingRing scratch;
    StagingRing readbacks;
    HazardTracker hazards;
    CommandList open;
    std::vector<backends::QueueValue> waits;
    std::deque<Completion> completions;
    uint64_t submitted = 0;
    std::mutex mutex;
};

CommandQueue::CommandQueue(Device& device, QueueKind kind,
                           std::unique_ptr<backends::BackendQueue> backend, Allocator& allocator,
                           TrafficCounters& traffic)
    : m_device(device), m_kind(kind),
      m_state(std::make_unique<State>(std::move(backend), allocator, traffic)) {}

CommandQueue::~CommandQueue() = default;

Device& CommandQueue::GetDevice() const {
    return m_device;
}

QueueKind CommandQueue::Kind() const {
    return m_kind;
}

Operation CommandQueue::Write(const BufferRange& destination, util::Span<const std::byte> bytes) {
    if (bytes.size() > destination.Bytes()) {
        throw util::Error(fmt::format("Write has {} bytes for a {}-byte range of buffer \"{}\"",
                                      bytes.size(), destination.Bytes(),
                                      destination.GetBuffer().Label()));
    }
    return Copy(destination.Slice(0, bytes.size()), Upload(bytes));
}

Operation CommandQueue::Copy(const BufferRange& destination, const BufferRange& source) {
    RequireOwned(destination);
    RequireOwned(source);
    if (source.Bytes() > destination.Bytes()) {
        throw util::Error(fmt::format("Copy has {} source bytes for a {}-byte destination",
                                      source.Bytes(), destination.Bytes()));
    }

    const Location to = Locate(destination);
    const Location from = Locate(source);
    const uint64_t bytes = source.Bytes();
    const bool overlapping = to.allocation == from.allocation && to.offset < from.offset + bytes &&
                             from.offset < to.offset + bytes;
    if (overlapping) {
        throw util::Error("Copy source and destination overlap");
    }

    const std::lock_guard<std::mutex> lock(m_state->mutex);
    if (bytes > 0) {
        m_state->RecordCopy(to, from, bytes);
        m_state->traffic.copiedBytes += bytes;
    }
    return {this, m_state->Pending()};
}

Operation CommandQueue::Fill(const BufferRange& destination, uint32_t value) {
    RequireOwned(destination);
    const Location to = Locate(destination);
    const uint64_t bytes = destination.Bytes();
    if (to.offset % sizeof(value) != 0 || bytes % sizeof(value) != 0) {
        throw util::Error(fmt::format("Fill needs a range aligned to {} bytes", sizeof(value)));
    }

    const std::lock_guard<std::mutex> lock(m_state->mutex);
    if (bytes > 0) {
        m_state->Record(FillCommand{to, bytes, value},
                        {Access{to.allocation.get(), to.offset, bytes, AccessMode::Write}});
    }
    return {this, m_state->Pending()};
}

BufferRange CommandQueue::Upload(util::Span<const std::byte> bytes) {
    const std::lock_guard<std::mutex> lock(m_state->mutex);
    const Location staged = m_state->uploads.Take(bytes.size(), m_state->Progress());
    std::copy(bytes.begin(), bytes.end(), staged.allocation->host.begin() + staged.offset);
    m_state->traffic.uploadedBytes += bytes.size();
    return MakeRef<Buffer>(Ref<Device>(&m_device),
                           BufferDesc{bytes.size(), MemoryType::Upload, "upload"},
                           staged.allocation, staged.offset)
        ->All();
}

BufferRange CommandQueue::Scratch(uint64_t bytes) {
    const std::lock_guard<std::mutex> lock(m_state->mutex);
    const Location staged = m_state->scratch.Take(bytes, m_state->Progress());
    return MakeRef<Buffer>(Ref<Device>(&m_device), BufferDesc{bytes, MemoryType::Device, "scratch"},
                           staged.allocation, staged.offset)
        ->All();
}

Download CommandQueue::ReadAsync(const BufferRange& source) {
    return ReadAsync(util::Span<const BufferRange>(&source, 1));
}

Download CommandQueue::ReadAsync(util::Span<const BufferRange> sources) {
    uint64_t total = 0;
    for (const BufferRange& source : sources) {
        RequireOwned(source);
        total += source.Bytes();
    }

    const std::lock_guard<std::mutex> lock(m_state->mutex);
    const Location staged = m_state->readbacks.Take(total, m_state->Progress());
    uint64_t offset = staged.offset;
    for (const BufferRange& source : sources) {
        if (source.Bytes() > 0) {
            m_state->RecordCopy({staged.allocation, offset}, Locate(source), source.Bytes());
        }
        offset += source.Bytes();
    }
    m_state->traffic.downloadedBytes += total;

    const Operation copied{this, m_state->Pending()};
    return Download(copied, MakeRef<Buffer>(Ref<Device>(&m_device),
                                            BufferDesc{total, MemoryType::Readback, "readback"},
                                            staged.allocation, staged.offset)
                                ->All());
}

Operation CommandQueue::ReadAsync(const BufferRange& source, util::Span<std::byte> destination) {
    RequireOwned(source);
    if (destination.size() != source.Bytes()) {
        throw util::Error(
            fmt::format("ReadAsync of {} bytes into {} bytes", source.Bytes(), destination.size()));
    }
    if (destination.empty()) {
        return Mark();
    }

    if (m_device.Has(Feature::HostMemoryAccess)) {
        m_state->traffic.downloadedBytes += destination.size();
        return Copy(m_device.Borrow(destination, {}, "readback")->All(), source);
    }

    const std::lock_guard<std::mutex> lock(m_state->mutex);
    return {this, m_state->StageRead(Locate(source), destination)};
}

void CommandQueue::Follow(const Operation& operation) {
    if (!operation.queue || operation.queue == this) {
        return;
    }

    CommandQueue& other = *operation.queue;
    if (&other.m_device != &m_device) {
        throw util::UnsupportedError("a queue follows only queues of its own device");
    }
    if (operation.value > other.Submitted()) {
        other.Flush();
    }

    const std::lock_guard<std::mutex> lock(m_state->mutex);
    m_state->waits.push_back({*other.m_state->backend, operation.value});
}

Operation CommandQueue::Mark() {
    const std::lock_guard<std::mutex> lock(m_state->mutex);
    return {this, m_state->Pending()};
}

Operation CommandQueue::Flush() {
    const std::lock_guard<std::mutex> lock(m_state->mutex);
    return {this, m_state->Submit()};
}

void CommandQueue::Wait(uint64_t value) {
    {
        const std::lock_guard<std::mutex> lock(m_state->mutex);
        if (value > m_state->submitted) {
            m_state->Submit();
        }
        if (value > m_state->submitted) {
            throw util::Error(fmt::format("waiting on submission {} of a queue that has made {}",
                                          value, m_state->submitted));
        }
    }

    m_state->backend->Wait(value);
    const std::lock_guard<std::mutex> lock(m_state->mutex);
    m_state->Drain(m_state->backend->Completed());
}

void CommandQueue::WaitIdle() {
    Wait(Flush().value);
}

uint64_t CommandQueue::Submitted() const {
    const std::lock_guard<std::mutex> lock(m_state->mutex);
    return m_state->submitted;
}

uint64_t CommandQueue::Completed() {
    const std::lock_guard<std::mutex> lock(m_state->mutex);
    const uint64_t completed = m_state->backend->Completed();
    m_state->Drain(completed);
    return completed;
}

void CommandQueue::RequireOwned(const BufferRange& range) const {
    const Buffer& buffer = range.GetBuffer();
    if (&buffer.GetDevice() != &m_device) {
        throw util::Error(
            fmt::format("buffer \"{}\" belongs to another device than its queue", buffer.Label()));
    }
}

} // namespace chrono_compute::device
