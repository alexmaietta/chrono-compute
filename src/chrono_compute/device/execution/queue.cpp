// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/execution/queue.h"

#include <algorithm>
#include <mutex>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "chrono_compute/device/backends/backend.h"
#include "chrono_compute/device/device.h"
#include "chrono_compute/device/execution/commands.h"
#include "chrono_compute/device/execution/kernels.h"
#include "chrono_compute/device/execution/recording.h"
#include "chrono_compute/device/execution/services.h"
#include "chrono_compute/device/execution/sinks.h"
#include "chrono_compute/device/execution/transient_arena.h"
#include "chrono_compute/device/memory/allocator.h"
#include "chrono_compute/device/memory/buffer_access.h"
#include "chrono_compute/util/error.h"

namespace chrono_compute::device {

struct CommandQueue::State {
    State(Device& device, std::unique_ptr<SubmissionSink> submissionSink,
          const DeviceServices& deviceServices)
        : services(deviceServices), arena(device, deviceServices.allocator),
          sink(std::move(submissionSink)) {}

    std::unique_lock<std::mutex> LockToRecord() {
        services.health.ThrowIfLost();
        return std::unique_lock<std::mutex>(mutex);
    }

    uint64_t Pending() const {
        return open.Empty() ? sink->Submitted() : sink->Submitted() + 1;
    }

    uint64_t Submit() {
        if (open.Empty()) {
            return sink->Submitted();
        }

        return sink->Submit(open.Finish());
    }

    const DeviceServices& services;
    TransientArena arena;
    Recording open;
    std::unique_ptr<SubmissionSink> sink;
    std::mutex mutex;
};

CommandQueue::CommandQueue(Device& device, QueueKind kind, std::unique_ptr<SubmissionSink> sink,
                           const DeviceServices& services)
    : m_device(device), m_kind(kind),
      m_state(std::make_unique<State>(device, std::move(sink), services)) {}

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

    const Location to = BufferAccess::Locate(destination);
    const Location from = BufferAccess::Locate(source);
    const uint64_t bytes = source.Bytes();
    const bool overlapping = &to.allocation.get() == &from.allocation.get() &&
                             to.offset < from.offset + bytes && from.offset < to.offset + bytes;
    if (overlapping) {
        throw util::Error("Copy source and destination overlap");
    }

    const std::unique_lock<std::mutex> lock = m_state->LockToRecord();
    if (bytes > 0) {
        m_state->open.RecordCopy(destination, source);
        m_state->open.CountCopiedBytes(bytes);
    }
    return Operation(shared_from_this(), m_state->Pending());
}

Operation CommandQueue::Fill(const BufferRange& destination, uint32_t value) {
    RequireOwned(destination);
    const Location to = BufferAccess::Locate(destination);
    const uint64_t bytes = destination.Bytes();
    if (to.offset % sizeof(value) != 0 || bytes % sizeof(value) != 0) {
        throw util::Error(fmt::format("Fill needs a range aligned to {} bytes", sizeof(value)));
    }

    const std::unique_lock<std::mutex> lock = m_state->LockToRecord();
    if (bytes > 0) {
        m_state->open.RecordFill(destination, value);
    }
    return Operation(shared_from_this(), m_state->Pending());
}

BufferRange CommandQueue::Upload(util::Span<const std::byte> bytes) {
    const std::unique_lock<std::mutex> lock = m_state->LockToRecord();
    const BufferRange staged = m_state->arena.Take(bytes.size(), MemoryType::Upload);
    std::copy(bytes.begin(), bytes.end(), staged.HostView().begin());
    m_state->services.traffic.uploadedBytes += bytes.size();
    return staged;
}

BufferRange CommandQueue::Scratch(uint64_t bytes) {
    const std::unique_lock<std::mutex> lock = m_state->LockToRecord();
    return m_state->arena.Take(bytes, MemoryType::Device);
}

Download CommandQueue::ReadAsync(const BufferRange& source) {
    return ReadAsync(util::Span<const BufferRange>(&source, 1));
}

Download CommandQueue::ReadAsync(util::Span<const BufferRange> sources) {
    m_state->sink->RequireExecution("ReadAsync");
    uint64_t total = 0;
    for (const BufferRange& source : sources) {
        RequireOwned(source);
        total += source.Bytes();
    }

    const std::unique_lock<std::mutex> lock = m_state->LockToRecord();
    const BufferRange staged = m_state->arena.Take(total, MemoryType::Readback);
    uint64_t offset = 0;
    for (const BufferRange& source : sources) {
        if (source.Bytes() > 0) {
            m_state->open.RecordCopy(staged.Slice(offset, source.Bytes()), source);
        }
        offset += source.Bytes();
    }
    m_state->services.traffic.downloadedBytes += total;
    return Download(Operation(shared_from_this(), m_state->Pending()), staged);
}

Operation CommandQueue::ReadAsync(const BufferRange& source, util::Span<std::byte> destination) {
    m_state->sink->RequireExecution("ReadAsync");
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
        m_state->services.traffic.downloadedBytes += destination.size();
        return Copy(m_device.Borrow(destination, {}, "readback")->All(), source);
    }

    const std::unique_lock<std::mutex> lock = m_state->LockToRecord();
    const BufferRange staged = m_state->arena.Take(destination.size(), MemoryType::Readback);
    m_state->open.RecordCopy(staged, source);
    m_state->services.traffic.downloadedBytes += destination.size();
    m_state->open.RunWhenComplete([host = staged.HostView(), destination] {
        std::copy(host.begin(), host.end(), destination.begin());
    });
    return Operation(shared_from_this(), m_state->Pending());
}

Operation CommandQueue::Launch(const EntryPointInfo& entry, const Extent& extent,
                               util::Span<const std::byte> params) {
    if (m_kind == QueueKind::Copy) {
        throw util::UnsupportedError(fmt::format(
            "a copy queue runs no kernels, so launch {} on a compute queue", entry.Name()));
    }
    RequireParamBytes(entry, params);
    const Groups groups = CountGroups(entry.GroupSize(), extent);
    const bool noThreads = groups.x == 0 || groups.y == 0 || groups.z == 0;
    if (noThreads) {
        return Mark();
    }

    const std::vector<PointerUse> uses =
        FindPointerUses(entry, params, m_state->services.allocator);
    std::vector<ResourceAccess> accesses;
    for (const PointerUse& use : uses) {
        const uint64_t bytes = use.allocation->bytes - use.start;
        accesses.push_back({*use.allocation, use.start, bytes, AccessMode::Write});
    }
    LaunchCommand launch{
        m_state->services.kernels.Load(entry), groups, {params.begin(), params.end()}};

    const std::unique_lock<std::mutex> lock = m_state->LockToRecord();
    if (entry.Passing() == ParamsPassing::ByAddress) {
        const BufferRange spilled = m_state->arena.Take(params.size(), MemoryType::Upload);
        std::copy(params.begin(), params.end(), spilled.HostView().begin());
        m_state->open.Retain(BufferAccess::Storage(spilled));
        launch.params = EncodeAddress(spilled.Address());
    }
    m_state->open.Record(std::move(launch), accesses, Stages::Compute);
    for (const PointerUse& use : uses) {
        m_state->open.Retain(use.allocation);
    }
    return Operation(shared_from_this(), m_state->Pending());
}

Operation CommandQueue::Launch(const Graph& graph) {
    m_state->sink->RequireExecution("Launching a graph");
    if (&graph.GetDevice() != &m_device) {
        throw util::Error("a queue launches only graphs captured on its own device");
    }
    const bool mayRunKernels = graph.m_kind != QueueKind::Copy;
    if (m_kind == QueueKind::Copy && mayRunKernels) {
        throw util::UnsupportedError("a copy queue launches only graphs captured on a copy queue");
    }

    const std::shared_ptr<const CapturedGraph> captured = graph.Share();
    const std::unique_lock<std::mutex> lock = m_state->LockToRecord();
    m_state->open.RecordGraph(captured);
    return Operation(shared_from_this(), m_state->Pending());
}

Ref<Graph> CommandQueue::Capture(const std::function<void(CommandQueue&)>& record) {
    auto sink = std::make_unique<CaptureSink>();
    CaptureSink& capture = *sink;
    const std::shared_ptr<CommandQueue> recorder(
        new CommandQueue(m_device, m_kind, std::move(sink), m_state->services));

    record(*recorder);
    recorder->Flush();
    return Ref<Graph>(
        new Graph(Ref<Device>(&m_device), m_kind, m_state->services, capture.Finish()));
}

void CommandQueue::Follow(const Operation& operation) {
    m_state->sink->RequireExecution("Follow");
    CommandQueue& other = operation.Queue();
    if (&other == this) {
        return;
    }
    if (&other.m_device != &m_device) {
        throw util::UnsupportedError("a queue follows only queues of its own device");
    }

    const backends::TimelinePoint point = other.FlushThrough(operation.Value());
    const std::unique_lock<std::mutex> lock = m_state->LockToRecord();
    m_state->open.Follow(point);
}

Operation CommandQueue::Mark() {
    const std::lock_guard<std::mutex> lock(m_state->mutex);
    return Operation(shared_from_this(), m_state->Pending());
}

Operation CommandQueue::Flush() {
    const std::lock_guard<std::mutex> lock(m_state->mutex);
    return Operation(shared_from_this(), m_state->Submit());
}

void CommandQueue::Wait(uint64_t value) {
    FlushThrough(value).timeline.get().Wait(value);
    const std::lock_guard<std::mutex> lock(m_state->mutex);
    m_state->sink->Retire(m_state->sink->Completed());
}

void CommandQueue::WaitIdle() {
    std::unique_lock<std::mutex> lock(m_state->mutex);
    const uint64_t pending = m_state->Pending();
    lock.unlock();
    Wait(pending);
}

uint64_t CommandQueue::Submitted() const {
    const std::lock_guard<std::mutex> lock(m_state->mutex);
    return m_state->sink->Submitted();
}

uint64_t CommandQueue::Completed() {
    m_state->sink->RequireExecution("Completed");
    const std::lock_guard<std::mutex> lock(m_state->mutex);
    const uint64_t completed = m_state->sink->Completed();
    m_state->sink->Retire(completed);
    return completed;
}

void CommandQueue::RequireOwned(const BufferRange& range) const {
    const Buffer& buffer = range.GetBuffer();
    if (&buffer.GetDevice() != &m_device) {
        throw util::Error(
            fmt::format("buffer \"{}\" belongs to another device than its queue", buffer.Label()));
    }
}

backends::TimelinePoint CommandQueue::FlushThrough(uint64_t value) {
    const std::lock_guard<std::mutex> lock(m_state->mutex);
    if (value > m_state->Pending()) {
        throw util::Error(fmt::format("submission {} is beyond the {} a queue has recorded", value,
                                      m_state->Pending()));
    }
    if (value > m_state->sink->Submitted()) {
        m_state->Submit();
    }
    return {m_state->sink->Timeline(), value};
}

Operation CommandQueue::Write(const Texture&, const TextureRegion&, util::Span<const std::byte>) {
    util::ThrowUnimplemented("CommandQueue::Write to a texture");
}

Download CommandQueue::ReadAsync(const Texture&, const TextureRegion&) {
    util::ThrowUnimplemented("CommandQueue::ReadAsync from a texture");
}

Operation CommandQueue::Copy(const Texture&, const TextureRegion&, const Texture&,
                             const TextureRegion&) {
    util::ThrowUnimplemented("CommandQueue::Copy between textures");
}

Operation CommandQueue::Copy(const Texture&, const TextureRegion&, const BufferRange&) {
    util::ThrowUnimplemented("CommandQueue::Copy from a buffer to a texture");
}

Operation CommandQueue::Copy(const BufferRange&, const Texture&, const TextureRegion&) {
    util::ThrowUnimplemented("CommandQueue::Copy from a texture to a buffer");
}

Operation CommandQueue::GenerateMips(const Texture&) {
    util::ThrowUnimplemented("CommandQueue::GenerateMips");
}

Operation CommandQueue::Launch(const EntryPointInfo&, const Extent&, util::Span<const std::byte>,
                               util::Span<const Access>) {
    util::ThrowUnimplemented("CommandQueue::Launch with declared accesses");
}

Operation CommandQueue::Record(const ExtensionCommandRecord&) {
    util::ThrowUnimplemented("CommandQueue::Record");
}

void CommandQueue::Wait(Timeline&, uint64_t) {
    util::ThrowUnimplemented("CommandQueue::Wait on a timeline");
}

void CommandQueue::Signal(Timeline&, uint64_t) {
    util::ThrowUnimplemented("CommandQueue::Signal");
}

int64_t CommandQueue::NativeStream() const {
    util::ThrowUnimplemented("CommandQueue::NativeStream");
}

void CommandQueue::FollowStream(int64_t) {
    util::ThrowUnimplemented("CommandQueue::FollowStream");
}

void CommandQueue::MakeStreamWait(const Operation&, int64_t) {
    util::ThrowUnimplemented("CommandQueue::MakeStreamWait");
}

std::optional<std::chrono::nanoseconds> CommandQueue::GpuTime(const Operation&) const {
    util::ThrowUnimplemented("CommandQueue::GpuTime");
}

} // namespace chrono_compute::device
