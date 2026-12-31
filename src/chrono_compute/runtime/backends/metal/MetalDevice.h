// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <memory>
#include <optional>
#include <vector>

#include "chrono_compute/runtime/backends/IDevice.h"
#include "chrono_compute/runtime/backends/metal/MetalCommandList.h"
#include "chrono_compute/runtime/backends/metal/MetalContext.h"
#include "chrono_compute/runtime/backends/metal/MetalKernel.h"
#include "chrono_compute/runtime/backends/metal/MetalRayTracing.h"

namespace chrono_compute {

class MetalDevice : public IDevice {
  public:
    MetalDevice(std::shared_ptr<const MetalContext> context, DeviceInfo info);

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

  private:
    std::shared_ptr<const MetalContext> m_context;
    DeviceInfo m_info;
    std::shared_ptr<MetalInternalKernel> m_gate_kernel;
    MetalRayTracing m_ray_tracing;
    std::optional<uint64_t> m_index_fault_block;
};

}  // namespace chrono_compute
