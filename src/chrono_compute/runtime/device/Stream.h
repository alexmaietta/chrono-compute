// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <mutex>

#include "chrono_compute/runtime/backends/ICommandList.h"
#include "chrono_compute/runtime/backends/ISwapchain.h"
#include "chrono_compute/runtime/device/Device.h"

namespace chrono_compute {

class Buffer;
struct CaptureCondition;
class Event;
class Graph;
class Readback;
class StreamState;

struct StreamOptions {
    QueueKind queue_kind = QueueKind::Compute;
    int priority = 0;
    QueueAccess queue_access = QueueAccess::Shared;
};

struct ScopedStreamOptions {
    bool sync_enter = true;
    bool sync_exit = false;
};

class LockedCommandList {
  public:
    LockedCommandList(std::mutex& mutex, ICommandList& commands);

    ICommandList& operator*() const;
    ICommandList* operator->() const;

  private:
    std::unique_lock<std::mutex> m_lock;
    ICommandList& m_commands;
};

class Stream {
  public:
    explicit Stream(const Device& device, StreamOptions options = {});
    Stream(const Device& device, std::unique_ptr<IQueue> queue);

    const Device& GetDevice() const;
    QueueKind GetQueueKind() const;
    int GetPriority() const;
    QueueAccess GetQueueAccess() const;
    LockedCommandList GetCommandList() const;
    IQueue& GetBackend() const;

    bool IsComplete() const;
    bool IsCapturing() const;

    void CopyFromHost(const Buffer& target, size_t offset, const void* data, size_t size) const;
    void CopyToHost(const Buffer& source, size_t offset, void* data, size_t size) const;
    Readback CopyToHostAsync(const Buffer& source, size_t offset, size_t size) const;

    Event RecordEvent() const;
    void RecordEvent(const Event& event) const;
    void WaitEvent(const Event& event) const;

    void WaitStream(const Stream& other) const;
    FenceMark MarkFence() const;
    void WaitFence(const FenceMark& mark) const;
    void RetireResource(std::shared_ptr<const void> resource) const;
    void Present(ISwapchain& swapchain, const PresentSource& source) const;
    void Flush() const;
    void Synchronize() const;

    bool operator==(const Stream& other) const;
    bool operator!=(const Stream& other) const;

  private:
    friend class Buffer;
    friend class Texture;
    friend class Device;
    friend class LaunchCounter;
    friend class ScopedGpuZone;

    friend void CaptureBegin(const Stream& stream);
    friend Graph CaptureEnd(const Stream& stream);
    friend void CaptureLaunch(const Graph& graph, const Stream& stream);

    friend void CaptureIf(
        const CaptureCondition& condition,
        const std::function<void()>& on_true,
        const std::function<void()>& on_false,
        const Stream& stream
    );
    friend void CaptureWhile(
        const CaptureCondition& condition,
        const std::function<void()>& while_body,
        int32_t max_iterations,
        const Stream& stream
    );

    Stream(Device device, std::shared_ptr<StreamState> state);

    Device m_device;
    std::shared_ptr<StreamState> m_state;
};

class ScopedStream {
  public:
    explicit ScopedStream(const Stream& stream, ScopedStreamOptions options = {});
    ~ScopedStream();

    ScopedStream(const ScopedStream&) = delete;
    ScopedStream& operator=(const ScopedStream&) = delete;

  private:
    ScopedDevice m_device_scope;
    Stream m_stream;
    Stream m_previous;
    ScopedStreamOptions m_options;
};

}  // namespace chrono_compute
