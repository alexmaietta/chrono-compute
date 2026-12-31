// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/cpu/CpuDevice.h"

#include <algorithm>
#include <thread>
#include <utility>

#include "chrono_compute/runtime/backends/cpu/CpuBackend.h"
#include "chrono_compute/runtime/backends/cpu/CpuBuffer.h"
#include "chrono_compute/runtime/backends/cpu/CpuCommandList.h"
#include "chrono_compute/runtime/backends/cpu/CpuFence.h"
#include "chrono_compute/runtime/backends/cpu/CpuQueue.h"
#include "chrono_compute/runtime/backends/cpu/CpuTimestamp.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/types/IndexFault.h"

namespace chrono_compute {

CpuDevice::CpuDevice(DeviceInfo info)
    : m_info(std::move(info)),
      m_pool(std::make_shared<CpuPool>(static_cast<int32_t>(std::thread::hardware_concurrency())))
{
}

const DeviceInfo& CpuDevice::GetInfo() const
{
    return m_info;
}

size_t CpuDevice::GetFreeMemory() const
{
    return std::min(ReadFreeHostMemory(), m_info.total_memory);
}

std::optional<MemoryPools> CpuDevice::MeasureMemoryPools() const
{
    return std::nullopt;
}

std::optional<std::vector<MemoryUse>> CpuDevice::ListDriverMemory() const
{
    return std::nullopt;
}

std::unique_ptr<IQueue> CpuDevice::CreateQueue(const QueueDesc& desc)
{
    return std::make_unique<CpuQueue>(m_pool, desc);
}

std::unique_ptr<ICommandList> CpuDevice::CreateCommandList(QueueKind kind, CommandListUsage)
{
    return std::make_unique<CpuCommandList>(kind);
}

std::unique_ptr<IFence> CpuDevice::CreateFence()
{
    return std::make_unique<CpuFence>();
}

std::unique_ptr<ITimestamp> CpuDevice::CreateTimestamp()
{
    return std::make_unique<CpuTimestamp>();
}

std::unique_ptr<IBuffer> CpuDevice::CreateBuffer(const BufferDesc& desc)
{
    return std::make_unique<CpuBuffer>(desc.size);
}

std::unique_ptr<ITexture> CpuDevice::CreateTexture(const TextureDesc&)
{
    throw UnsupportedError("{} has no textures", m_info.name);
}

std::unique_ptr<ISampledTexture> CpuDevice::CreateSampledTexture(
    const ITexture&,
    const SamplerDesc&
)
{
    throw UnsupportedError("{} has no textures", m_info.name);
}

std::unique_ptr<IStorageTexture> CpuDevice::CreateStorageTexture(const ITexture&)
{
    throw UnsupportedError("{} has no textures", m_info.name);
}

std::unique_ptr<IKernel> CpuDevice::CreateKernel(const KernelCode& code)
{
    return std::make_unique<CpuKernel>(code, m_index_faults);
}

std::unique_ptr<IGraphicsPipeline> CpuDevice::CreateGraphicsPipeline(const GraphicsPipelineDesc&)
{
    throw UnsupportedError("{} cannot draw", m_info.name);
}

std::unique_ptr<ISwapchain> CpuDevice::CreateSwapchain(const SwapchainDesc&)
{
    throw UnsupportedError("{} cannot present to a surface", m_info.name);
}

void CpuDevice::BindIndexFaults(const IBuffer& block)
{
    m_index_faults = {block.GetDeviceAddress(), block.GetSize() / sizeof(IndexFaultBlock)};
}

IRayTracing& CpuDevice::GetRayTracing()
{
    throw UnsupportedError("{} has no ray tracing", m_info.name);
}

}  // namespace chrono_compute
