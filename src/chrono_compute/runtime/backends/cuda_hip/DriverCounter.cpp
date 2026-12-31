// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/cuda_hip/DriverCounter.h"

#include <utility>
#include <variant>

#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/core/Logger.h"

namespace chrono_compute {

DriverCounter::DriverCounter(std::shared_ptr<const DriverContext> context, IDevice& device)
    : m_context(std::move(context)),
      m_device(device),
      m_buffer(device.CreateBuffer({sizeof(uint64_t), MemoryType::DeviceLocal})),
      m_memory(m_context, nullptr, m_buffer),
      m_queue(device.CreateQueue({QueueKind::Compute, 0, QueueAccess::Shared})),
      m_updated(device.CreateFence())
{
    Clear();
}

DriverCounter::~DriverCounter()
{
    try
    {
        if (m_last_value > 0)
            m_updated->Wait(m_last_value);
        m_context->CallOrWarn(m_context->GetApi().synchronize);
    }
    catch (const Error& error)
    {
        LogWarning("Waiting for a shared counter failed, {}", error.what());
    }
}

void DriverCounter::MakeWait(void* stream, const FenceMark& mark)
{
    if (mark.value > m_last_value)
        Follow(mark);
    WaitForValue(stream, mark.value);
}

void DriverCounter::ReleaseCompleted()
{
    const uint64_t completed = m_updated->GetCompletedValue();
    while (!m_updates.empty() && m_updates.front().value <= completed)
        m_updates.pop_front();
}

void DriverCounter::Clear()
{
    const DriverApi& api = m_context->GetApi();
    const std::shared_ptr<void> stream = m_context->CreateStream(0);
    const unsigned char zero = 0;
    m_context->Call(api.fill_memory, m_memory.GetAddress(), zero, sizeof(uint64_t), stream.get());
    m_context->Call(api.synchronize_stream, stream.get());
}

void DriverCounter::Follow(const FenceMark& mark)
{
    Update update = {
        mark.value,
        mark.fence,
        m_device.CreateBuffer({sizeof(mark.value), MemoryType::Upload}),
        m_device.CreateCommandList(QueueKind::Compute, CommandListUsage::Once)
    };
    update.upload->Write(0, &mark.value, sizeof(mark.value));
    update.commands->CopyBuffer({*update.upload, 0, *m_buffer, 0, sizeof(mark.value)});

    m_queue->Wait(*mark.fence, mark.value);
    if (m_last_value > 0)
        m_queue->Wait(*m_updated, m_last_value);
    m_queue->Submit(*update.commands, *m_updated, mark.value);

    m_last_value = mark.value;
    m_updates.push_back(std::move(update));
}

void DriverCounter::WaitForValue(void* stream, uint64_t value) const
{
    constexpr unsigned until_at_least = 0;
    constexpr uint64_t every_bit = ~uint64_t{0};
    const uint64_t address = m_memory.GetAddress();

    const auto& wait_value = m_context->GetApi().counters->wait_value;
    if (const auto* wait = std::get_if<DriverWaitValue>(&wait_value))
        m_context->Call(*wait, stream, address, value, until_at_least);
    else
        m_context->Call(
            std::get<DriverMaskedWaitValue>(wait_value),
            stream,
            address,
            value,
            until_at_least,
            every_bit
        );
}

}  // namespace chrono_compute
