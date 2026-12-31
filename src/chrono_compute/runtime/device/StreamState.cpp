// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/device/StreamState.h"

#include <algorithm>
#include <cstddef>
#include <utility>

#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/core/Logger.h"
#include "chrono_compute/runtime/device/DeviceState.h"

namespace chrono_compute {

StreamState::ReleasingLock::ReleasingLock(StreamState& state)
    : m_state(state),
      m_lock(state.m_mutex)
{
}

StreamState::ReleasingLock::~ReleasingLock()
{
    const std::vector<Submission> completed = m_state.m_submissions.TakeCompleted();
    m_lock.unlock();
}

std::shared_ptr<StreamState> StreamState::Create(
    const DeviceState& device,
    std::unique_ptr<IQueue> queue
)
{
    const auto release = [](StreamState* state) {
        try
        {
            state->Finish();
        }
        catch (const Error& error)
        {
            LogWarning("A stream and the work it holds were left unfreed, {}", error.what());
            return;
        }
        delete state;
    };
    return {new StreamState(device, std::move(queue)), release};
}

StreamState::StreamState(const DeviceState& device, std::unique_ptr<IQueue> queue)
    : m_device(device.backend),
      m_internal_memory(device.internal_memory),
      m_submissions(device, std::move(queue)),
      m_recording(m_device->CreateCommandList(GetQueueKind(), CommandListUsage::Once)),
      m_transfers(m_internal_memory),
      m_root_predicate(
          m_internal_memory->CreateBuffer("predicates", {sizeof(uint32_t), MemoryType::Upload})
      )
{
    const uint32_t is_reached = 1;
    m_root_predicate->Write(0, &is_reached, sizeof(is_reached));
}

QueueKind StreamState::GetQueueKind() const
{
    return m_submissions.GetBackend().GetKind();
}

QueueAccess StreamState::GetQueueAccess() const
{
    return m_submissions.GetBackend().GetAccess();
}

int StreamState::GetPriority() const
{
    return m_submissions.GetBackend().GetPriority();
}

LockedCommandList StreamState::GetCommandList()
{
    return LockedCommandList(m_mutex, *m_recording);
}

IQueue& StreamState::GetQueue() const
{
    return m_submissions.GetBackend();
}

bool StreamState::IsComplete() const
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    return m_recording->IsEmpty() && HasReached(m_submissions.GetSubmittedValue());
}

bool StreamState::IsCapturing() const
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    return m_capture.has_value();
}

bool StreamState::HasReached(uint64_t value) const
{
    return m_submissions.GetCompletedValue() >= value;
}

void StreamState::Retire(std::shared_ptr<const void> resource)
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    m_retired.push_back(std::move(resource));
}

void StreamState::CopyBuffer(const BufferCopy& copy)
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    RecordCopy(copy);
}

void StreamState::CopyBufferToTexture(const BufferToTextureCopy& copy)
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    RequireOutsideCapture("Copying into a texture");
    m_recording->CopyBufferToTexture(copy);
}

void StreamState::CopyTextureToBuffer(const TextureToBufferCopy& copy)
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    RequireOutsideCapture("Copying out of a texture");
    m_recording->CopyTextureToBuffer(copy);
}

void StreamState::CopyTextureToTexture(const TextureToTextureCopy& copy)
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    RequireOutsideCapture("Copying between textures");
    m_recording->CopyTextureToTexture(copy);
}

void StreamState::ClearTexture(ITexture& texture)
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    RequireOutsideCapture("Clearing a texture");
    m_recording->ClearTexture(texture);
}

void StreamState::CopyFromHost(IBuffer& target, size_t offset, const void* data, size_t size)
{
    RequireRange(target, offset, size);

    const ReleasingLock lock(*this);
    if (m_capture)
        UploadForCapture(target, offset, data, size);
    else
        UploadThroughRing(target, offset, data, size);
}

void StreamState::CopyToHost(const IBuffer& source, size_t offset, void* data, size_t size)
{
    RequireRange(source, offset, size);

    const ReleasingLock lock(*this);
    RequireOutsideCapture("Copying to the host");

    IBuffer& read_back = m_transfers.GetReadBack();
    std::byte* bytes = static_cast<std::byte*>(data);
    for (size_t copied = 0; copied < size;)
    {
        const size_t chunk = std::min(size - copied, read_back.GetSize());
        m_recording->CopyBuffer({source, offset + copied, read_back, 0, chunk});
        Submit();
        WaitLocked(m_submissions.GetSubmittedValue());
        read_back.Read(0, bytes + copied, chunk);
        copied += chunk;
    }
}

StagedRead StreamState::StageRead(const IBuffer& source, size_t offset, size_t size)
{
    RequireRange(source, offset, size);

    const ReleasingLock lock(*this);
    RequireOutsideCapture("Reading back");
    ReleaseCompleted(m_submissions.GetCompletedValue());

    std::shared_ptr<IBuffer> staged = m_transfers.TakeStagedRead(size);
    if (size > 0)
        m_recording->CopyBuffer({source, offset, *staged, 0, size});
    m_retired.push_back(staged);
    Submit();
    return {std::move(staged), m_submissions.GetSubmittedValue()};
}

uint64_t StreamState::StageConstants(const void* data, size_t size)
{
    const ReleasingLock lock(*this);
    if (m_capture)
        return m_capture->Upload(*m_internal_memory, data, size).GetDeviceAddress();
    return m_transfers.GetUploads().GetDeviceAddress() + Stage(data, size);
}

uint64_t StreamState::Mark()
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    RequireOutsideCapture("Recording an event");

    Submit();
    return m_submissions.GetSubmittedValue();
}

FenceMark StreamState::MarkFence()
{
    const uint64_t value = Mark();
    return m_submissions.GetMark(value);
}

uint64_t StreamState::Mark(ITimestamp& timestamp)
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    RequireOutsideCapture("Recording an event");

    m_recording->WriteTimestamp(timestamp);
    Submit();
    return m_submissions.GetSubmittedValue();
}

uint64_t StreamState::WriteTimestamp(ITimestamp& timestamp)
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    m_recording->WriteTimestamp(timestamp);
    return m_submissions.GetSubmittedValue() + 1;
}

void StreamState::BeginLabel(const std::string& name)
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    m_recording->BeginLabel(name.c_str());
    m_labels.push_back(name);
}

void StreamState::EndLabel()
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    if (m_labels.empty())
        throw ArgumentError("Ending a label needs one that is open");

    m_recording->EndLabel();
    m_labels.pop_back();
}

void StreamState::Wait(const std::shared_ptr<StreamState>& source, uint64_t value)
{
    if (source.get() != this)
        Wait(source->m_submissions.GetMark(value));
}

void StreamState::Wait(const FenceMark& mark)
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    RequireOutsideCapture("Waiting for other work");

    if (mark.fence->GetCompletedValue() >= mark.value)
        return;

    Submit();
    m_submissions.WaitOnQueue(mark);
    m_retired.push_back(mark.fence);
}

void StreamState::WaitFor(uint64_t value)
{
    m_submissions.WaitOnHost(value);

    const ReleasingLock lock(*this);
    ReleaseCompleted(value);
    m_submissions.DeliverReports();
}

void StreamState::Flush()
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    RequireOutsideCapture("Flushing");
    Submit();
}

void StreamState::Synchronize()
{
    const ReleasingLock lock(*this);
    RequireOutsideCapture("Synchronizing");

    Submit();
    WaitLocked(m_submissions.GetSubmittedValue());
}

void StreamState::Finish()
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    if (!m_capture)
        Submit();
    m_submissions.WaitOnHost(m_submissions.GetSubmittedValue());
}

void StreamState::BeginCapture()
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    RequireOutsideCapture("Starting a capture");

    Submit();
    ReplaceRecording(CommandListUsage::Replay);
    m_capture.emplace();
}

CapturedCommands StreamState::EndCapture()
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    if (!m_capture)
        throw ArgumentError("Ending a capture needs a stream that is capturing");

    RetainedResources resources = m_capture->TakeUploads();
    resources.insert(resources.end(), m_retired.begin(), m_retired.end());
    m_capture.reset();

    return {GetQueueKind(), ReplaceRecording(CommandListUsage::Once), std::move(resources)};
}

void StreamState::BeginConditional(const ConditionalPredicate& predicate, const CopyKernels& copies)
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    if (!m_capture)
        throw ArgumentError("Conditional work needs a stream that is capturing");

    m_capture->BeginConditional(*m_recording, predicate, copies);
}

void StreamState::EndConditional()
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    m_capture->EndConditional(*m_recording);
}

void StreamState::DispatchUngated(const KernelDispatch& dispatch)
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    if (m_capture)
        m_capture->DispatchUngated(*m_recording, dispatch);
    else
        m_recording->Dispatch(dispatch);
}

uint64_t StreamState::FindEnclosingPredicate() const
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    const std::optional<ConditionalPredicate> enclosing =
        m_capture ? m_capture->FindPredicate() : std::nullopt;
    if (!enclosing)
        return m_root_predicate->GetDeviceAddress();
    return enclosing->buffer.GetDeviceAddress() + enclosing->offset;
}

void StreamState::Replay(const std::shared_ptr<const void>& graph, const CapturedCommands& captured)
{
    if (captured.queue_kind != GetQueueKind())
        throw ArgumentError(
            "A graph replays only on a stream of the queue kind it was captured on"
        );

    const std::lock_guard<std::mutex> lock(m_mutex);
    RequireOutsideCapture("Launching a graph");

    Submit();
    m_submissions.Submit(*captured.commands, {graph});
}

void StreamState::Present(ISwapchain& swapchain, const PresentSource& source)
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    RequireOutsideCapture("Presenting");

    Submit();
    m_submissions.Acquire(swapchain);
    swapchain.Record(*m_recording, source);
    Submit();
    m_submissions.Present(swapchain);
}

void StreamState::RequireOutsideCapture(const char* action) const
{
    if (m_capture)
        throw UnsupportedError("{} cannot be captured", action);
}

void StreamState::RecordCopy(const BufferCopy& copy)
{
    if (m_capture)
        m_capture->Copy(*m_recording, copy);
    else
        m_recording->CopyBuffer(copy);
}

void StreamState::WaitLocked(uint64_t value)
{
    m_submissions.WaitOnHost(value);
    ReleaseCompleted(value);
    m_submissions.DeliverReports();
}

std::shared_ptr<ICommandList> StreamState::ReplaceRecording(CommandListUsage usage)
{
    for (size_t open = 0; open < m_labels.size(); ++open)
        m_recording->EndLabel();

    std::shared_ptr<ICommandList> replaced = std::move(m_recording);
    m_recording = m_device->CreateCommandList(GetQueueKind(), usage);
    for (const std::string& label : m_labels)
        m_recording->BeginLabel(label.c_str());
    return replaced;
}

void StreamState::Submit()
{
    if (m_recording->IsEmpty() && m_retired.empty())
        return;

    std::shared_ptr<ICommandList> commands = ReplaceRecording(CommandListUsage::Once);

    RetainedResources retained = std::exchange(m_retired, {});
    retained.push_back(commands);

    m_submissions.Submit(*commands, std::move(retained));
}

void StreamState::ReleaseCompleted(uint64_t completed_value)
{
    m_submissions.ReleaseCompleted(completed_value);
    m_transfers.ReleaseUploads(completed_value);
}

void StreamState::UploadForCapture(IBuffer& target, size_t offset, const void* data, size_t size)
{
    if (size > 0)
        RecordCopy({m_capture->Upload(*m_internal_memory, data, size), 0, target, offset, size});
}

void StreamState::UploadThroughRing(IBuffer& target, size_t offset, const void* data, size_t size)
{
    const IBuffer& uploads = m_transfers.GetUploads();
    const std::byte* bytes = static_cast<const std::byte*>(data);
    for (size_t copied = 0; copied < size;)
    {
        const size_t chunk = std::min(size - copied, uploads.GetSize());
        const size_t staged = Stage(bytes + copied, chunk);
        m_recording->CopyBuffer({uploads, staged, target, offset + copied, chunk});
        copied += chunk;
    }
}

size_t StreamState::Stage(const void* data, size_t size)
{
    ReleaseCompleted(m_submissions.GetCompletedValue());

    const uint64_t next = m_submissions.GetSubmittedValue() + 1;
    if (const std::optional<size_t> offset = m_transfers.StageUpload(data, size, next))
        return *offset;

    Submit();
    const uint64_t submitted = m_submissions.GetSubmittedValue();
    WaitLocked(submitted);
    return *m_transfers.StageUpload(data, size, submitted + 1);
}

}  // namespace chrono_compute
