// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/device/Stream.h"

#include <utility>

#include "chrono_compute/runtime/device/Buffer.h"
#include "chrono_compute/runtime/device/DeviceState.h"
#include "chrono_compute/runtime/device/Event.h"
#include "chrono_compute/runtime/device/Readback.h"

namespace chrono_compute {

LockedCommandList::LockedCommandList(std::mutex& mutex, ICommandList& commands)
    : m_lock(mutex),
      m_commands(commands)
{
}

ICommandList& LockedCommandList::operator*() const
{
    return m_commands;
}

ICommandList* LockedCommandList::operator->() const
{
    return &m_commands;
}

Stream::Stream(const Device& device, StreamOptions options)
    : Stream(
          device,
          device.GetBackend().CreateQueue(
              {options.queue_kind, options.priority, options.queue_access}
          )
      )
{
}

Stream::Stream(const Device& device, std::unique_ptr<IQueue> queue)
    : m_device(device),
      m_state(StreamState::Create(*device.m_state, std::move(queue)))
{
    device.m_state->AddStream(m_state);
}

Stream::Stream(Device device, std::shared_ptr<StreamState> state)
    : m_device(std::move(device)),
      m_state(std::move(state))
{
}

const Device& Stream::GetDevice() const
{
    return m_device;
}

QueueKind Stream::GetQueueKind() const
{
    return m_state->GetQueueKind();
}

QueueAccess Stream::GetQueueAccess() const
{
    return m_state->GetQueueAccess();
}

int Stream::GetPriority() const
{
    return m_state->GetPriority();
}

LockedCommandList Stream::GetCommandList() const
{
    return m_state->GetCommandList();
}

IQueue& Stream::GetBackend() const
{
    return m_state->GetQueue();
}

bool Stream::IsComplete() const
{
    return m_state->IsComplete();
}

bool Stream::IsCapturing() const
{
    return m_state->IsCapturing();
}

void Stream::CopyFromHost(const Buffer& target, size_t offset, const void* data, size_t size) const
{
    RequireSameDevice(m_device, target.GetDevice());
    m_state->CopyFromHost(target.GetBackend(), offset, data, size);
}

void Stream::CopyToHost(const Buffer& source, size_t offset, void* data, size_t size) const
{
    RequireSameDevice(m_device, source.GetDevice());
    m_state->CopyToHost(source.GetBackend(), offset, data, size);
}

Readback Stream::CopyToHostAsync(const Buffer& source, size_t offset, size_t size) const
{
    RequireSameDevice(m_device, source.GetDevice());

    StagedRead staged = m_state->StageRead(source.GetBackend(), offset, size);
    const ReadbackState state = {{m_state, staged.value}, std::move(staged.buffer), size};
    return Readback(std::make_shared<const ReadbackState>(state));
}

Event Stream::RecordEvent() const
{
    const Event event(m_device);
    RecordEvent(event);
    return event;
}

void Stream::RecordEvent(const Event& event) const
{
    RequireSameDevice(m_device, event.GetDevice());

    EventState& state = *event.m_state;
    const uint64_t value = state.timestamp ? m_state->Mark(*state.timestamp) : m_state->Mark();
    state.SetMark({m_state, value});
}

void Stream::WaitEvent(const Event& event) const
{
    RequireSameDevice(m_device, event.GetDevice());

    const std::optional<EventMark> mark = event.m_state->GetMark();
    if (mark)
        m_state->Wait(mark->stream, mark->value);
}

void Stream::WaitStream(const Stream& other) const
{
    WaitEvent(other.RecordEvent());
}

FenceMark Stream::MarkFence() const
{
    return m_state->MarkFence();
}

void Stream::WaitFence(const FenceMark& mark) const
{
    m_state->Wait(mark);
}

void Stream::RetireResource(std::shared_ptr<const void> resource) const
{
    m_state->Retire(std::move(resource));
}

void Stream::Present(ISwapchain& swapchain, const PresentSource& source) const
{
    m_state->Present(swapchain, source);
}

void Stream::Flush() const
{
    m_state->Flush();
}

void Stream::Synchronize() const
{
    m_state->Synchronize();
}

bool Stream::operator==(const Stream& other) const
{
    return m_state == other.m_state;
}

bool Stream::operator!=(const Stream& other) const
{
    return m_state != other.m_state;
}

ScopedStream::ScopedStream(const Stream& stream, ScopedStreamOptions options)
    : m_device_scope(stream.GetDevice()),
      m_stream(stream),
      m_previous(stream.GetDevice().GetStream()),
      m_options(options)
{
    if (m_options.sync_enter)
        m_stream.WaitStream(m_previous);
    m_stream.GetDevice().SetStream(m_stream);
}

ScopedStream::~ScopedStream()
{
    if (m_options.sync_exit)
        m_previous.WaitStream(m_stream);
    m_stream.GetDevice().SetStream(m_previous);
}

}  // namespace chrono_compute
