// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "chrono_compute/runtime/backends/BackendRegistry.h"
#include "chrono_compute/runtime/backends/IDevice.h"

namespace chrono_compute {

class ForwardingDevice : public IDevice {
  public:
    explicit ForwardingDevice(const std::string& alias)
        : m_device(CreateBackendDevice(alias))
    {
    }

    std::unique_ptr<IBuffer> CreateBuffer(const BufferDesc& desc) override
    {
        return m_device->CreateBuffer(desc);
    }

    const DeviceInfo& GetInfo() const override
    {
        return m_device->GetInfo();
    }

    size_t GetFreeMemory() const override
    {
        return m_device->GetFreeMemory();
    }

    std::optional<MemoryPools> MeasureMemoryPools() const override
    {
        return m_device->MeasureMemoryPools();
    }

    std::optional<std::vector<MemoryUse>> ListDriverMemory() const override
    {
        return m_device->ListDriverMemory();
    }

    std::unique_ptr<IQueue> CreateQueue(const QueueDesc& desc) override
    {
        return m_device->CreateQueue(desc);
    }

    std::unique_ptr<ICommandList> CreateCommandList(QueueKind kind, CommandListUsage usage) override
    {
        return m_device->CreateCommandList(kind, usage);
    }

    std::unique_ptr<IFence> CreateFence() override
    {
        return m_device->CreateFence();
    }

    std::unique_ptr<ITimestamp> CreateTimestamp() override
    {
        return m_device->CreateTimestamp();
    }

    std::unique_ptr<ITexture> CreateTexture(const TextureDesc& desc) override
    {
        return m_device->CreateTexture(desc);
    }

    std::unique_ptr<ISampledTexture> CreateSampledTexture(
        const ITexture& texture,
        const SamplerDesc& desc
    ) override
    {
        return m_device->CreateSampledTexture(texture, desc);
    }

    std::unique_ptr<IStorageTexture> CreateStorageTexture(const ITexture& texture) override
    {
        return m_device->CreateStorageTexture(texture);
    }

    std::unique_ptr<IKernel> CreateKernel(const KernelCode& code) override
    {
        return m_device->CreateKernel(code);
    }

    std::unique_ptr<IGraphicsPipeline> CreateGraphicsPipeline(
        const GraphicsPipelineDesc& desc
    ) override
    {
        return m_device->CreateGraphicsPipeline(desc);
    }

    std::unique_ptr<ISwapchain> CreateSwapchain(const SwapchainDesc& desc) override
    {
        return m_device->CreateSwapchain(desc);
    }

    void BindIndexFaults(const IBuffer& block) override
    {
        m_device->BindIndexFaults(block);
    }

    IRayTracing& GetRayTracing() override
    {
        return m_device->GetRayTracing();
    }

  private:
    std::unique_ptr<IDevice> m_device;
};

}  // namespace chrono_compute
