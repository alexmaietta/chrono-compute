// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/metal/MetalQueue.h"

#include <iterator>
#include <utility>

#include "chrono_compute/runtime/backends/metal/MetalCommandList.h"
#include "chrono_compute/runtime/backends/metal/MetalFence.h"
#include "chrono_compute/runtime/core/Error.h"

namespace chrono_compute {

namespace {

QueueDesc ChooseSupportedDesc(const QueueDesc& desc)
{
    constexpr int only_priority = 0;
    return {desc.kind, only_priority, desc.access};
}

NS::SharedPtr<MTL4::CommandQueue> CreateQueue(const MetalContext& context)
{
    const MetalPool pool;
    auto queue = NS::TransferPtr(context.GetDevice().newMTL4CommandQueue());
    if (!queue)
        throw DriverError("Creating a queue on {} failed", context.GetAlias());

    context.AttachMemory(*queue.get());
    return queue;
}

}  // namespace

MetalQueue::MetalQueue(std::shared_ptr<const MetalContext> context, const QueueDesc& desc)
    : m_context(std::move(context)),
      m_desc(ChooseSupportedDesc(desc)),
      m_queue(CreateQueue(*m_context))
{
}

QueueKind MetalQueue::GetKind() const
{
    return m_desc.kind;
}

int MetalQueue::GetPriority() const
{
    return m_desc.priority;
}

QueueAccess MetalQueue::GetAccess() const
{
    return m_desc.access;
}

MTL4::CommandQueue& MetalQueue::GetHandle() const
{
    return *m_queue.get();
}

void MetalQueue::Wait(const IFence& fence, uint64_t value)
{
    static_cast<const MetalFence&>(fence).MakeWait(*m_queue.get(), value);
}

void MetalQueue::Submit(ICommandList& commands, IFence& fence, uint64_t signal_value)
{
    const MetalPool pool;
    auto& list = static_cast<MetalCommandList&>(commands);
    auto& signal = static_cast<MetalFence&>(fence);
    list.Prepare();

    MetalSubmission submission = TakeSubmission();
    submission.commands->beginCommandBuffer(submission.allocator.get());
    list.Encode(*submission.commands.get(), submission.bindings);
    submission.commands->endCommandBuffer();

    Commit(*submission.commands.get());
    signal.Signal(*m_queue.get(), signal_value);
    list.MarkSubmitted(signal, signal_value);

    submission.event = signal.GetEvent();
    submission.value = signal_value;
    m_submissions.push_back(std::move(submission));
}

MetalSubmission MetalQueue::TakeSubmission()
{
    const bool has_finished =
        !m_submissions.empty() &&
        m_submissions.front().event->signaledValue() >= m_submissions.front().value;
    if (has_finished)
    {
        MetalSubmission submission = std::move(m_submissions.front());
        m_submissions.pop_front();
        submission.allocator->reset();
        return submission;
    }

    MTL::Device& device = m_context->GetDevice();
    MetalSubmission submission = {
        NS::TransferPtr(device.newCommandAllocator()),
        NS::TransferPtr(device.newCommandBuffer()),
        CreateBindings(device),
        {},
        0
    };
    if (!submission.allocator || !submission.commands)
        throw DriverError("Creating a command buffer on {} failed", m_context->GetAlias());
    return submission;
}

void MetalQueue::Commit(const MTL4::CommandBuffer& commands)
{
    const auto options = NS::TransferPtr(MTL4::CommitOptions::alloc()->init());
    options->addFeedbackHandler([context = m_context](MTL4::CommitFeedback* feedback) {
        if (const NS::Error* const error = feedback->error())
            context->ReportFailure(DescribeMetalError(error));
    });

    m_context->CommitMemory();
    const MTL4::CommandBuffer* const submitted[] = {&commands};
    m_queue->commit(submitted, std::size(submitted), options.get());
}

}  // namespace chrono_compute
