// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/cuda_hip/DriverDevice.h"

#include <utility>

#include "chrono_compute/runtime/backends/cuda_hip/DriverBuffer.h"
#include "chrono_compute/runtime/backends/cuda_hip/DriverCommandList.h"
#include "chrono_compute/runtime/backends/cuda_hip/DriverFence.h"
#include "chrono_compute/runtime/backends/cuda_hip/DriverKernel.h"
#include "chrono_compute/runtime/backends/cuda_hip/DriverQueue.h"
#include "chrono_compute/runtime/backends/cuda_hip/DriverSampledTexture.h"
#include "chrono_compute/runtime/backends/cuda_hip/DriverStorageTexture.h"
#include "chrono_compute/runtime/backends/cuda_hip/DriverTexture.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/types/IndexFault.h"

namespace chrono_compute {

DriverDevice::DriverDevice(std::shared_ptr<const DriverContext> context, DeviceInfo info)
    : m_context(std::move(context)),
      m_info(std::move(info)),
      m_clock(std::make_shared<DriverClock>(m_context)),
      m_graph_setters(std::make_shared<DriverGraphSetters>(m_context))
{
}

const DeviceInfo& DriverDevice::GetInfo() const
{
    return m_info;
}

size_t DriverDevice::GetFreeMemory() const
{
    size_t free = 0;
    size_t total = 0;
    m_context->Call(m_context->GetApi().get_memory, &free, &total);
    return free;
}

std::optional<MemoryPools> DriverDevice::MeasureMemoryPools() const
{
    return std::nullopt;
}

std::optional<std::vector<MemoryUse>> DriverDevice::ListDriverMemory() const
{
    return std::nullopt;
}

const std::shared_ptr<const DriverContext>& DriverDevice::GetContext() const
{
    return m_context;
}

std::unique_ptr<IQueue> DriverDevice::CreateQueue(const QueueDesc& desc)
{
    return std::make_unique<DriverQueue>(m_context, desc);
}

std::unique_ptr<ICommandList> DriverDevice::CreateCommandList(
    QueueKind kind,
    CommandListUsage usage
)
{
    return std::make_unique<DriverCommandList>(m_context, m_graph_setters, kind, usage);
}

std::unique_ptr<IFence> DriverDevice::CreateFence()
{
    return std::make_unique<DriverFence>(m_context);
}

std::unique_ptr<ITimestamp> DriverDevice::CreateTimestamp()
{
    return std::make_unique<DriverTimestamp>(m_context, m_clock);
}

std::unique_ptr<IBuffer> DriverDevice::CreateBuffer(const BufferDesc& desc)
{
    return std::make_unique<DriverBuffer>(m_context, desc);
}

std::unique_ptr<ITexture> DriverDevice::CreateTexture(const TextureDesc& desc)
{
    return std::make_unique<DriverTexture>(m_context, desc);
}

std::unique_ptr<ISampledTexture> DriverDevice::CreateSampledTexture(
    const ITexture& texture,
    const SamplerDesc& desc
)
{
    return std::make_unique<DriverSampledTexture>(
        m_context, static_cast<const DriverTexture&>(texture), desc
    );
}

std::unique_ptr<IStorageTexture> DriverDevice::CreateStorageTexture(const ITexture& texture)
{
    return std::make_unique<DriverStorageTexture>(
        m_context, static_cast<const DriverTexture&>(texture)
    );
}

std::unique_ptr<IKernel> DriverDevice::CreateKernel(const KernelCode& code)
{
    return std::make_unique<DriverKernel>(m_context, code, m_index_faults);
}

std::unique_ptr<IGraphicsPipeline> DriverDevice::CreateGraphicsPipeline(const GraphicsPipelineDesc&)
{
    throw UnsupportedError("{} cannot draw", m_info.name);
}

std::unique_ptr<ISwapchain> DriverDevice::CreateSwapchain(const SwapchainDesc&)
{
    throw UnsupportedError("{} cannot present to a surface", m_info.name);
}

void DriverDevice::BindIndexFaults(const IBuffer& block)
{
    m_index_faults = {block.GetDeviceAddress(), block.GetSize() / sizeof(IndexFaultBlock)};
}

IRayTracing& DriverDevice::GetRayTracing()
{
    throw UnsupportedError("{} has no ray tracing", m_info.name);
}

}  // namespace chrono_compute
