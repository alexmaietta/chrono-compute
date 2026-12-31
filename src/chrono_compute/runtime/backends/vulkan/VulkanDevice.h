// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <set>
#include <vector>

#include "chrono_compute/runtime/backends/IDevice.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanContext.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanRayTracing.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanSampledTexture.h"

namespace chrono_compute {

class VulkanDevice : public IDevice {
  public:
    VulkanDevice(std::shared_ptr<const VulkanContext> context, DeviceInfo info);

    const DeviceInfo& GetInfo() const override;
    size_t GetFreeMemory() const override;
    std::optional<MemoryPools> MeasureMemoryPools() const override;
    std::optional<std::vector<MemoryUse>> ListDriverMemory() const override;

    std::unique_ptr<IQueue> CreateQueue(const QueueDesc& desc) override;
    std::unique_ptr<ICommandList> CreateCommandList(
        QueueKind kind,
        CommandListUsage usage
    ) override;
    std::unique_ptr<IFence> CreateFence() override;
    std::unique_ptr<ITimestamp> CreateTimestamp() override;

    std::unique_ptr<IBuffer> CreateBuffer(const BufferDesc& desc) override;
    std::unique_ptr<ITexture> CreateTexture(const TextureDesc& desc) override;
    std::unique_ptr<ISampledTexture> CreateSampledTexture(
        const ITexture& texture,
        const SamplerDesc& desc
    ) override;
    std::unique_ptr<IStorageTexture> CreateStorageTexture(const ITexture& texture) override;
    std::unique_ptr<IKernel> CreateKernel(const KernelCode& code) override;
    std::unique_ptr<IGraphicsPipeline> CreateGraphicsPipeline(
        const GraphicsPipelineDesc& desc
    ) override;
    std::unique_ptr<ISwapchain> CreateSwapchain(const SwapchainDesc& desc) override;

    void BindIndexFaults(const IBuffer& block) override;

    IRayTracing& GetRayTracing() override;

    const VulkanContext& GetContext() const;
    const std::shared_ptr<const VulkanContext>& GetSharedContext() const;

  private:
    VulkanSharedQueue& ChooseQueue(const QueueDesc& desc);

    std::shared_ptr<const VulkanContext> m_context;
    DeviceInfo m_info;
    std::optional<VulkanRayTracing> m_ray_tracing;
    VulkanSamplerCache m_samplers;
    std::map<const VulkanSharedQueue*, uint32_t> m_queue_users;
    std::set<const VulkanSharedQueue*> m_exclusive_queues;
    std::mutex m_queue_mutex;
};

}  // namespace chrono_compute
