// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/cuda_hip/DriverOrder.h"

#include <algorithm>

#include "chrono_compute/runtime/backends/cuda_hip/DriverFence.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/core/Logger.h"

namespace chrono_compute {

namespace {

struct HostSignal {
    std::shared_ptr<IFence> fence;
    uint64_t value;
};

void SignalFromHost(void* data)
{
    const std::unique_ptr<const HostSignal> signal(static_cast<const HostSignal*>(data));
    try
    {
        signal->fence->Signal(signal->value);
    }
    catch (const Error& error)
    {
        LogError("Signaling another API's fence failed, {}", error.what());
    }
}

}  // namespace

DriverImportedFence::DriverImportedFence(
    std::shared_ptr<const DriverContext> context,
    SharedHandle handle
)
    : m_context(std::move(context))
{
#if defined(_WIN32)
    constexpr int timeline_handle = 10;
#else
    constexpr int timeline_handle = 9;
#endif
    DriverSemaphoreImport desc = {};
    desc.type = timeline_handle;
    desc.handle.native = handle.Get();

    const DriverSemaphoreApi& semaphores = *m_context->GetApi().semaphores;
    m_context->Call(semaphores.import_semaphore, &m_semaphore, &desc);
    if (semaphores.handle_owner == HandleOwner::Driver)
        handle.Release();
}

DriverImportedFence::~DriverImportedFence()
{
    const DriverApi& api = m_context->GetApi();
    m_context->CallOrWarn(api.synchronize);
    m_context->CallOrWarn(api.semaphores->destroy_semaphore, m_semaphore);
}

void DriverImportedFence::MakeWait(void* stream, uint64_t value) const
{
    DriverSemaphoreValue wait = {};
    wait.value = value;
    m_context->Call(
        m_context->GetApi().semaphores->wait_semaphores, &m_semaphore, &wait, 1u, stream
    );
}

void DriverImportedFence::Signal(void* stream, uint64_t value) const
{
    DriverSemaphoreValue signal = {};
    signal.value = value;
    m_context->Call(
        m_context->GetApi().semaphores->signal_semaphores, &m_semaphore, &signal, 1u, stream
    );
}

NativeDriverOrder::NativeDriverOrder(std::shared_ptr<const DriverContext> context)
    : m_context(std::move(context))
{
}

void NativeDriverOrder::MakeWait(void* stream, const FenceMark& mark)
{
    static_cast<const DriverFence&>(*mark.fence).MakeWait(stream, mark.value);
}

std::optional<FenceMark> NativeDriverOrder::Signal(void* stream)
{
    constexpr uint64_t only_value = 1;
    const auto fence = std::make_shared<DriverFence>(m_context);
    fence->Signal(stream, only_value);
    return FenceMark{fence, only_value};
}

ImportedDriverOrder::ImportedDriverOrder(
    std::shared_ptr<const DriverContext> context,
    IDevice& device
)
    : m_context(std::move(context)),
      m_device(device)
{
}

void ImportedDriverOrder::MakeWait(void* stream, const FenceMark& mark)
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    Import(mark.fence)->MakeWait(stream, mark.value);
}

std::optional<FenceMark> ImportedDriverOrder::Signal(void* stream)
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    SignaledFence& signaled = m_signals[{stream, std::this_thread::get_id()}];
    if (!signaled.fence)
    {
        signaled.fence = m_device.CreateFence();
        signaled.imported =
            std::make_shared<const DriverImportedFence>(m_context, signaled.fence->Share());
    }

    signaled.imported->Signal(stream, ++signaled.value);
    return FenceMark{signaled.fence, signaled.value};
}

std::shared_ptr<const DriverImportedFence> ImportedDriverOrder::Import(
    const std::shared_ptr<const IFence>& fence
)
{
    const auto is_gone = [](const ImportedFence& entry) { return entry.fence.expired(); };
    m_imports.erase(std::remove_if(m_imports.begin(), m_imports.end(), is_gone), m_imports.end());

    const auto found =
        std::find_if(m_imports.begin(), m_imports.end(), [&](const ImportedFence& entry) {
            return entry.fence.lock() == fence;
        });
    if (found != m_imports.end())
        return found->imported;

    auto imported = std::make_shared<const DriverImportedFence>(m_context, fence->Share());
    m_imports.push_back({fence, imported});
    return imported;
}

CountedDriverOrder::CountedDriverOrder(
    std::shared_ptr<const DriverContext> context,
    IDevice& device
)
    : m_context(std::move(context)),
      m_device(device)
{
}

CountedDriverOrder::~CountedDriverOrder()
{
    m_context->CallOrWarn(m_context->GetApi().synchronize);
}

void CountedDriverOrder::MakeWait(void* stream, const FenceMark& mark)
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    FindCounter(mark.fence).MakeWait(stream, mark);
}

std::optional<FenceMark> CountedDriverOrder::Signal(void* stream)
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    SignaledFence& signaled = m_signals[{stream, std::this_thread::get_id()}];
    if (!signaled.fence)
        signaled.fence = m_device.CreateFence();

    auto signal = std::make_unique<HostSignal>(HostSignal{signaled.fence, signaled.value + 1});
    m_context->Call(
        m_context->GetApi().counters->launch_host_function, stream, SignalFromHost, signal.get()
    );
    signal.release();
    return FenceMark{signaled.fence, ++signaled.value};
}

DriverCounter& CountedDriverOrder::FindCounter(const std::shared_ptr<const IFence>& fence)
{
    for (const FollowedFence& entry : m_counters)
        entry.counter->ReleaseCompleted();
    const auto is_gone = [](const FollowedFence& entry) { return entry.fence.expired(); };
    m_counters.erase(
        std::remove_if(m_counters.begin(), m_counters.end(), is_gone), m_counters.end()
    );

    const auto found =
        std::find_if(m_counters.begin(), m_counters.end(), [&](const FollowedFence& entry) {
            return entry.fence.lock() == fence;
        });
    if (found != m_counters.end())
        return *found->counter;

    m_counters.push_back({fence, std::make_unique<DriverCounter>(m_context, m_device)});
    return *m_counters.back().counter;
}

std::unique_ptr<IDriverOrder> CreateDriverOrder(
    const std::shared_ptr<const DriverContext>& context,
    IDevice& device
)
{
    if (device.GetInfo().backend_kind != BackendKind::Vulkan)
        return std::make_unique<NativeDriverOrder>(context);
    if (context->GetApi().semaphores)
        return std::make_unique<ImportedDriverOrder>(context, device);
    return std::make_unique<CountedDriverOrder>(context, device);
}

}  // namespace chrono_compute
