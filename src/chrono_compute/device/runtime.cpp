// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/runtime.h"

#include <utility>

namespace chrono_compute::device {
namespace {

struct ThreadState {
    Ref<Device> device;
    std::optional<std::reference_wrapper<CommandQueue>> queue;
};

ThreadState& GetThreadState() {
    thread_local ThreadState state;
    return state;
}

} // namespace

CommandQueue& SelectQueue(const BufferRange& range) {
    Device& device = range.GetBuffer().GetDevice();
    const bool current = GetThreadState().device.Get() == &device;
    return current ? CurrentQueue() : device.GetQueue();
}

Device& CurrentDevice() {
    ThreadState& state = GetThreadState();
    if (!state.device) {
        state.device = Device::Get();
    }
    return *state.device;
}

void SetDevice(Ref<Device> device) {
    ThreadState& state = GetThreadState();
    state.device = std::move(device);
    state.queue.reset();
}

CommandQueue& CurrentQueue() {
    const ThreadState& state = GetThreadState();
    return state.queue ? state.queue->get() : CurrentDevice().GetQueue();
}

ThreadScope::ThreadScope()
    : m_previousDevice(GetThreadState().device), m_previousQueue(GetThreadState().queue) {}

ThreadScope::~ThreadScope() {
    ThreadState& state = GetThreadState();
    state.device = std::move(m_previousDevice);
    state.queue = m_previousQueue;
}

ScopedDevice::ScopedDevice(Ref<Device> device) {
    SetDevice(std::move(device));
}

ScopedQueue::ScopedQueue(CommandQueue& queue) {
    ThreadState& state = GetThreadState();
    state.device = Ref<Device>(&queue.GetDevice());
    state.queue = queue;
}

Ref<Buffer> CreateBuffer(uint64_t bytes, std::string label) {
    return CurrentDevice().CreateBuffer({bytes, MemoryType::Device, std::move(label)});
}

Ref<Buffer> CreateBuffer(util::Span<const std::byte> bytes, std::string label) {
    Ref<Buffer> buffer = CreateBuffer(bytes.size(), std::move(label));
    Write(buffer->All(), bytes);
    return buffer;
}

Ref<Buffer> Borrow(util::Span<std::byte> memory, std::shared_ptr<void> keep, std::string label) {
    return CurrentDevice().Borrow(memory, std::move(keep), std::move(label));
}

Operation Write(const BufferRange& destination, util::Span<const std::byte> bytes) {
    return SelectQueue(destination).Write(destination, bytes);
}

Operation Copy(const BufferRange& destination, const BufferRange& source) {
    return SelectQueue(destination).Copy(destination, source);
}

Operation Fill(const BufferRange& destination, uint32_t value) {
    return SelectQueue(destination).Fill(destination, value);
}

BufferRange Upload(util::Span<const std::byte> bytes) {
    return CurrentQueue().Upload(bytes);
}

Download ReadAsync(const BufferRange& source) {
    return SelectQueue(source).ReadAsync(source);
}

Operation ReadAsync(const BufferRange& source, util::Span<std::byte> destination) {
    return SelectQueue(source).ReadAsync(source, destination);
}

Operation Launch(const EntryPointInfo& entry, const Extent& extent,
                 util::Span<const std::byte> params) {
    return CurrentQueue().Launch(entry, extent, params);
}

void Follow(const Operation& operation) {
    CurrentQueue().Follow(operation);
}

Operation Launch(const Graph& graph) {
    return CurrentQueue().Launch(graph);
}

Ref<Graph> Capture(const std::function<void()>& record) {
    return CurrentQueue().Capture([&record](CommandQueue& recorder) {
        const ScopedQueue scope(recorder);
        record();
    });
}

Operation Mark() {
    return CurrentQueue().Mark();
}

Operation Flush() {
    return CurrentQueue().Flush();
}

void Synchronize() {
    CurrentDevice().Synchronize();
}

} // namespace chrono_compute::device
