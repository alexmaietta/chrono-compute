// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/device/SubmissionQueue.h"

#include <utility>

#include "chrono_compute/runtime/device/DeviceHealth.h"
#include "chrono_compute/runtime/device/DeviceState.h"
#include "chrono_compute/runtime/device/KernelReports.h"

namespace chrono_compute {

SubmissionQueue::SubmissionQueue(const DeviceState& device, std::unique_ptr<IQueue> queue)
    : m_reports(device.reports),
      m_health(device.health),
      m_queue(std::move(queue)),
      m_fence(device.backend->CreateFence())
{
    m_health->Watch(m_fence);
}

IQueue& SubmissionQueue::GetBackend() const
{
    return *m_queue;
}

uint64_t SubmissionQueue::GetCompletedValue() const
{
    return m_fence->GetCompletedValue();
}

uint64_t SubmissionQueue::GetSubmittedValue() const
{
    return m_submitted;
}

FenceMark SubmissionQueue::GetMark(uint64_t value) const
{
    return {m_fence, value};
}

void SubmissionQueue::Submit(ICommandList& commands, RetainedResources retained)
{
    const uint64_t value = m_submitted + 1;
    m_reports->AddSubmission({m_fence, value});
    m_in_flight.push_back({value, std::move(retained)});
    m_health->Run([&] { m_queue->Submit(commands, *m_fence, value); });
    m_submitted = value;
}

void SubmissionQueue::WaitOnQueue(const FenceMark& mark)
{
    m_health->Watch(mark.fence);
    m_health->Run([&] { m_queue->Wait(*mark.fence, mark.value); });
}

void SubmissionQueue::WaitOnHost(uint64_t value) const
{
    m_health->Wait(*m_fence, value);
}

void SubmissionQueue::Acquire(ISwapchain& swapchain)
{
    m_health->Run([&] { swapchain.Acquire(*m_queue); });
}

void SubmissionQueue::Present(ISwapchain& swapchain)
{
    m_health->Run([&] { swapchain.Present(*m_queue, *m_fence, m_submitted); });
}

void SubmissionQueue::ReleaseCompleted(uint64_t completed_value)
{
    while (!m_in_flight.empty() && m_in_flight.front().value <= completed_value)
    {
        m_completed.push_back(std::move(m_in_flight.front()));
        m_in_flight.pop_front();
    }
}

std::vector<Submission> SubmissionQueue::TakeCompleted()
{
    return std::exchange(m_completed, {});
}

void SubmissionQueue::DeliverReports()
{
    m_reports->Deliver();
}

}  // namespace chrono_compute
