// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/metal/MetalDevice.h"

#include <algorithm>
#include <utility>

#include "ConditionalDispatch_kernels.h"
#include "chrono_compute/runtime/backends/metal/MetalBuffer.h"
#include "chrono_compute/runtime/backends/metal/MetalFence.h"
#include "chrono_compute/runtime/backends/metal/MetalGraphicsPipeline.h"
#include "chrono_compute/runtime/backends/metal/MetalKernel.h"
#include "chrono_compute/runtime/backends/metal/MetalQueue.h"
#include "chrono_compute/runtime/backends/metal/MetalSwapchain.h"
#include "chrono_compute/runtime/backends/metal/MetalTexture.h"
#include "chrono_compute/runtime/backends/metal/MetalTextureHandles.h"
#include "chrono_compute/runtime/backends/metal/MetalTimestamp.h"
#include "chrono_compute/runtime/core/Error.h"

namespace chrono_compute {

MetalDevice::MetalDevice(std::shared_ptr<const MetalContext> context, DeviceInfo info)
    : m_context(std::move(context)),
      m_info(std::move(info)),
      m_gate_kernel(std::make_shared<MetalInternalKernel>(m_context, metal::ApplyPredicate.code)),
      m_ray_tracing(m_context)
{
}

const DeviceInfo& MetalDevice::GetInfo() const
{
    return m_info;
}

size_t MetalDevice::GetFreeMemory() const
{
    const size_t used = m_context->GetDevice().currentAllocatedSize();
    return m_info.total_memory - std::min(used, m_info.total_memory);
}

std::optional<MemoryPools> MetalDevice::MeasureMemoryPools() const
{
    return std::nullopt;
}

std::optional<std::vector<MemoryUse>> MetalDevice::ListDriverMemory() const
{
    return std::nullopt;
}

std::unique_ptr<IQueue> MetalDevice::CreateQueue(const QueueDesc& desc)
{
    return std::make_unique<MetalQueue>(m_context, desc);
}

std::unique_ptr<ICommandList> MetalDevice::CreateCommandList(QueueKind kind, CommandListUsage)
{
    return std::make_unique<MetalCommandList>(m_context, m_gate_kernel, kind);
}

std::unique_ptr<IFence> MetalDevice::CreateFence()
{
    return std::make_unique<MetalFence>(m_context);
}

std::unique_ptr<ITimestamp> MetalDevice::CreateTimestamp()
{
    return std::make_unique<MetalTimestamp>(m_context);
}

std::unique_ptr<IBuffer> MetalDevice::CreateBuffer(const BufferDesc& desc)
{
    return std::make_unique<MetalBuffer>(m_context, desc);
}

std::unique_ptr<ITexture> MetalDevice::CreateTexture(const TextureDesc& desc)
{
    return std::make_unique<MetalTexture>(m_context, desc);
}

std::unique_ptr<ISampledTexture> MetalDevice::CreateSampledTexture(
    const ITexture& texture,
    const SamplerDesc& desc
)
{
    if (!HasUsage(texture.GetDesc().usage, TextureUsage::Sampled))
        throw ArgumentError("Only a texture made for sampling can be sampled");
    return std::make_unique<MetalSampledTexture>(m_context, texture, desc);
}

std::unique_ptr<IStorageTexture> MetalDevice::CreateStorageTexture(const ITexture& texture)
{
    return std::make_unique<MetalStorageTexture>(m_context, texture);
}

std::unique_ptr<IKernel> MetalDevice::CreateKernel(const KernelCode& code)
{
    return std::make_unique<MetalKernel>(*m_context, code, m_index_fault_block);
}

std::unique_ptr<IGraphicsPipeline> MetalDevice::CreateGraphicsPipeline(
    const GraphicsPipelineDesc& desc
)
{
    return std::make_unique<MetalGraphicsPipeline>(*m_context, desc, m_index_fault_block);
}

std::unique_ptr<ISwapchain> MetalDevice::CreateSwapchain(const SwapchainDesc& desc)
{
    return std::make_unique<MetalSwapchain>(m_context, desc);
}

void MetalDevice::BindIndexFaults(const IBuffer& block)
{
    m_index_fault_block = block.GetDeviceAddress();
}

IRayTracing& MetalDevice::GetRayTracing()
{
    if (!m_info.supports_ray_tracing)
        throw UnsupportedError("{} has no ray tracing", m_info.name);
    return m_ray_tracing;
}

}  // namespace chrono_compute
