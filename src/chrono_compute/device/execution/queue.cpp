// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/execution/queue.h"

#include <algorithm>
#include <cstring>
#include <deque>
#include <functional>
#include <mutex>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "chrono_compute/device/backends/backend.h"
#include "chrono_compute/device/device.h"
#include "chrono_compute/device/execution/commands.h"
#include "chrono_compute/device/execution/hazards.h"
#include "chrono_compute/device/execution/kernel_cache.h"
#include "chrono_compute/device/execution/recording.h"
#include "chrono_compute/device/execution/services.h"
#include "chrono_compute/device/execution/staging.h"
#include "chrono_compute/device/execution/traffic.h"
#include "chrono_compute/device/memory/allocator.h"
#include "chrono_compute/util/error.h"

namespace chrono_compute::device {
namespace {

bool IsEmpty(const Groups& groups) {
    return groups.x == 0 || groups.y == 0 || groups.z == 0;
}

struct PointerUses {
    std::vector<Access> accesses;
    Retained retained;
};

PointerUses FindPointerUses(const EntryPointInfo& entry, util::Span<const std::byte> params,
                            const Allocator& allocator) {
    PointerUses uses;
    for (const uint32_t offset : entry.PointerOffsets()) {
        uint64_t address = 0;
        std::memcpy(&address, params.data() + offset, sizeof(address));
        if (address == 0) {
            continue;
        }

        std::shared_ptr<const Allocation> allocation = allocator.Find(address);
        if (!allocation) {
            throw util::Error(fmt::format("kernel {} has a pointer at params byte {} to {:#x}, "
                                          "which no buffer of its device holds",
                                          entry.Name(), offset, address));
        }
        const uint64_t start = address - allocation->address;
        uses.accesses.push_back(
            {allocation.get(), start, allocation->bytes - start, AccessMode::Write});
        uses.retained.push_back(std::move(allocation));
    }
    return uses;
}

class QueueSink {
  public:
    QueueSink(Device& device, std::unique_ptr<backends::BackendQueue> backend,
              Allocator& allocator);

    uint64_t Submit(RecordedWork work);
    void Retire(uint64_t completed);
    BufferRange Transient(uint64_t bytes, MemoryType memory);

    uint64_t Submitted() const;
    uint64_t Completed() const;
    backends::BackendTimeline& Timeline() const;

  private:
    struct SubmittedWork {
        uint64_t value = 0;
        Retained retained;
        HostCompletions completions;
    };

    StagingRing& Ring(MemoryType memory);

    std::deque<SubmittedWork> m_unfinished;
    std::unique_ptr<backends::BackendQueue> m_backend;
    backends::BackendTimeline& m_timeline;
    StagingRing m_uploads;
    StagingRing m_scratch;
    StagingRing m_readbacks;
    uint64_t m_submitted = 0;
};

QueueSink::QueueSink(Device& device, std::unique_ptr<backends::BackendQueue> backend,
                     Allocator& allocator)
    : m_backend(std::move(backend)), m_timeline(m_backend->Timeline()),
      m_uploads(device, allocator, MemoryType::Upload, "upload"),
      m_scratch(device, allocator, MemoryType::Device, "scratch"),
      m_readbacks(device, allocator, MemoryType::Readback, "readback") {}

uint64_t QueueSink::Submit(RecordedWork work) {
    m_submitted = m_backend->Submit(std::move(work.commands), std::move(work.waits));
    m_unfinished.push_back({m_submitted, std::move(work.retained), std::move(work.completions)});
    Retire(Completed());
    return m_submitted;
}

void QueueSink::Retire(uint64_t completed) {
    while (!m_unfinished.empty() && m_unfinished.front().value <= completed) {
        for (const std::function<void()>& completion : m_unfinished.front().completions) {
            completion();
        }
        m_unfinished.pop_front();
    }
}

BufferRange QueueSink::Transient(uint64_t bytes, MemoryType memory) {
    return Ring(memory).Take(bytes, {m_submitted + 1, Completed()});
}

uint64_t QueueSink::Submitted() const {
    return m_submitted;
}

uint64_t QueueSink::Completed() const {
    return m_timeline.Completed();
}

backends::BackendTimeline& QueueSink::Timeline() const {
    return m_timeline;
}

StagingRing& QueueSink::Ring(MemoryType memory) {
    switch (memory) {
        case MemoryType::Upload:
            return m_uploads;
        case MemoryType::Device:
            return m_scratch;
        case MemoryType::Readback:
            return m_readbacks;
        case MemoryType::Shared:
            break;
    }
    throw util::Error(fmt::format("a queue has no transient memory of type {}", int(memory)));
}

} // namespace

struct CommandQueue::State {
    State(Device& device, std::unique_ptr<backends::BackendQueue> backend,
          const DeviceServices& services)
        : traffic(services.traffic), open(services.traffic),
          sink(device, std::move(backend), services.allocator) {}

    uint64_t Pending() const {
        return open.Empty() ? sink.Submitted() : sink.Submitted() + 1;
    }

    uint64_t Submit() {
        return open.Empty() ? sink.Submitted() : sink.Submit(open.Finish());
    }

    TrafficCounters& traffic;
    Recording open;
    QueueSink sink;
    std::mutex mutex;
};

CommandQueue::CommandQueue(Device& device, QueueKind kind,
                           std::unique_ptr<backends::BackendQueue> backend,
                           const DeviceServices& services)
    : m_device(device), m_kind(kind), m_services(services),
      m_state(std::make_unique<State>(device, std::move(backend), services)) {}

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
    const bool overlapping = &to.allocation.get() == &from.allocation.get() &&
                             to.offset < from.offset + bytes && from.offset < to.offset + bytes;
    if (overlapping) {
        throw util::Error("Copy source and destination overlap");
    }

    const std::lock_guard<std::mutex> lock(m_state->mutex);
    if (bytes > 0) {
        m_state->open.RecordCopy(destination, source);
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
        m_state->open.RecordFill(destination, value);
    }
    return {this, m_state->Pending()};
}

BufferRange CommandQueue::Upload(util::Span<const std::byte> bytes) {
    const std::lock_guard<std::mutex> lock(m_state->mutex);
    const BufferRange staged = m_state->sink.Transient(bytes.size(), MemoryType::Upload);
    std::copy(bytes.begin(), bytes.end(), staged.HostView().begin());
    m_state->traffic.uploadedBytes += bytes.size();
    return staged;
}

BufferRange CommandQueue::Scratch(uint64_t bytes) {
    const std::lock_guard<std::mutex> lock(m_state->mutex);
    return m_state->sink.Transient(bytes, MemoryType::Device);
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
    const BufferRange staged = m_state->sink.Transient(total, MemoryType::Readback);
    uint64_t offset = 0;
    for (const BufferRange& source : sources) {
        if (source.Bytes() > 0) {
            m_state->open.RecordCopy(staged.Slice(offset, source.Bytes()), source);
        }
        offset += source.Bytes();
    }
    m_state->traffic.downloadedBytes += total;
    return Download({this, m_state->Pending()}, staged);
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

    const bool borrowsDestination =
        m_device.Has(Feature::HostMemoryAccess) && m_device.Has(Feature::HostMemoryImport);
    if (borrowsDestination) {
        m_state->traffic.downloadedBytes += destination.size();
        return Copy(m_device.Borrow(destination, {}, "readback")->All(), source);
    }

    const std::lock_guard<std::mutex> lock(m_state->mutex);
    const BufferRange staged = m_state->sink.Transient(destination.size(), MemoryType::Readback);
    m_state->open.RecordCopy(staged, source);
    m_state->traffic.downloadedBytes += destination.size();
    m_state->open.RunWhenComplete([staged, destination] {
        const util::Span<const std::byte> host = staged.HostView();
        std::copy(host.begin(), host.end(), destination.begin());
    });
    return {this, m_state->Pending()};
}

Operation CommandQueue::Launch(const EntryPointInfo& entry, const Extent& extent,
                               util::Span<const std::byte> params) {
    if (params.size() != entry.ParamBytes()) {
        throw util::Error(fmt::format("kernel {} takes {} bytes of params, not {}", entry.Name(),
                                      entry.ParamBytes(), params.size()));
    }
    const Groups groups = CountGroups(entry.GroupSize(), extent);
    if (IsEmpty(groups)) {
        return Mark();
    }

    PointerUses uses = FindPointerUses(entry, params, m_services.allocator);
    LaunchCommand launch{m_services.kernels.Load(entry), groups, {params.begin(), params.end()}};

    const std::lock_guard<std::mutex> lock(m_state->mutex);
    m_state->open.Record(std::move(launch), uses.accesses, std::move(uses.retained));
    return {this, m_state->Pending()};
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
    m_state->open.Follow({other.m_state->sink.Timeline(), operation.value});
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
        if (value > m_state->sink.Submitted()) {
            m_state->Submit();
        }
        if (value > m_state->sink.Submitted()) {
            throw util::Error(fmt::format("waiting on submission {} of a queue that has made {}",
                                          value, m_state->sink.Submitted()));
        }
    }

    m_state->sink.Timeline().Wait(value);
    const std::lock_guard<std::mutex> lock(m_state->mutex);
    m_state->sink.Retire(m_state->sink.Completed());
}

void CommandQueue::WaitIdle() {
    Wait(Flush().value);
}

uint64_t CommandQueue::Submitted() const {
    const std::lock_guard<std::mutex> lock(m_state->mutex);
    return m_state->sink.Submitted();
}

uint64_t CommandQueue::Completed() {
    const std::lock_guard<std::mutex> lock(m_state->mutex);
    const uint64_t completed = m_state->sink.Completed();
    m_state->sink.Retire(completed);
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
