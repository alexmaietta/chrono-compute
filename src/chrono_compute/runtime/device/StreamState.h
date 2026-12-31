// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <vector>

#include "chrono_compute/runtime/backends/IDevice.h"
#include "chrono_compute/runtime/backends/ISwapchain.h"
#include "chrono_compute/runtime/device/CaptureRecording.h"
#include "chrono_compute/runtime/device/HostTransfers.h"
#include "chrono_compute/runtime/device/InternalMemory.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/device/SubmissionQueue.h"

namespace chrono_compute {

struct DeviceState;

struct CapturedCommands {
    QueueKind queue_kind;
    std::shared_ptr<ICommandList> commands;
    RetainedResources resources;
};

struct StagedRead {
    std::shared_ptr<const IBuffer> buffer;
    uint64_t value;
};

class StreamState {
  public:
    static std::shared_ptr<StreamState> Create(
        const DeviceState& device,
        std::unique_ptr<IQueue> queue
    );

    StreamState(const StreamState&) = delete;
    StreamState& operator=(const StreamState&) = delete;

    QueueKind GetQueueKind() const;
    int GetPriority() const;
    QueueAccess GetQueueAccess() const;
    LockedCommandList GetCommandList();
    IQueue& GetQueue() const;
    bool IsComplete() const;
    bool IsCapturing() const;
    bool HasReached(uint64_t value) const;

    void Retire(std::shared_ptr<const void> resource);
    void CopyBuffer(const BufferCopy& copy);
    void CopyBufferToTexture(const BufferToTextureCopy& copy);
    void CopyTextureToBuffer(const TextureToBufferCopy& copy);
    void CopyTextureToTexture(const TextureToTextureCopy& copy);
    void ClearTexture(ITexture& texture);
    void CopyFromHost(IBuffer& target, size_t offset, const void* data, size_t size);
    void CopyToHost(const IBuffer& source, size_t offset, void* data, size_t size);
    StagedRead StageRead(const IBuffer& source, size_t offset, size_t size);
    uint64_t StageConstants(const void* data, size_t size);
    uint64_t Mark();
    uint64_t Mark(ITimestamp& timestamp);
    FenceMark MarkFence();
    uint64_t WriteTimestamp(ITimestamp& timestamp);
    void BeginLabel(const std::string& name);
    void EndLabel();
    void Wait(const std::shared_ptr<StreamState>& source, uint64_t value);
    void Wait(const FenceMark& mark);
    void WaitFor(uint64_t value);
    void Flush();
    void Synchronize();
    void Finish();

    void BeginCapture();
    CapturedCommands EndCapture();
    void BeginConditional(const ConditionalPredicate& predicate, const CopyKernels& copies);
    void EndConditional();
    void DispatchUngated(const KernelDispatch& dispatch);
    uint64_t FindEnclosingPredicate() const;
    void Replay(const std::shared_ptr<const void>& graph, const CapturedCommands& captured);
    void Present(ISwapchain& swapchain, const PresentSource& source);

  private:
    StreamState(const DeviceState& device, std::unique_ptr<IQueue> queue);
    ~StreamState() = default;

    class ReleasingLock {
      public:
        explicit ReleasingLock(StreamState& state);
        ~ReleasingLock();

        ReleasingLock(const ReleasingLock&) = delete;
        ReleasingLock& operator=(const ReleasingLock&) = delete;

      private:
        StreamState& m_state;
        std::unique_lock<std::mutex> m_lock;
    };

    void RequireOutsideCapture(const char* action) const;
    void RecordCopy(const BufferCopy& copy);
    void WaitLocked(uint64_t value);
    std::shared_ptr<ICommandList> ReplaceRecording(CommandListUsage usage);
    void Submit();
    void ReleaseCompleted(uint64_t completed_value);
    void UploadForCapture(IBuffer& target, size_t offset, const void* data, size_t size);
    void UploadThroughRing(IBuffer& target, size_t offset, const void* data, size_t size);
    size_t Stage(const void* data, size_t size);

    mutable std::mutex m_mutex;
    std::shared_ptr<IDevice> m_device;
    std::shared_ptr<InternalMemory> m_internal_memory;
    SubmissionQueue m_submissions;

    std::shared_ptr<ICommandList> m_recording;
    RetainedResources m_retired;
    std::vector<std::string> m_labels;
    std::optional<CaptureRecording> m_capture;

    HostTransfers m_transfers;
    std::shared_ptr<IBuffer> m_root_predicate;
};

}  // namespace chrono_compute
