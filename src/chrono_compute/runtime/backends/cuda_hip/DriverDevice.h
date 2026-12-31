// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <memory>
#include <optional>
#include <vector>

#include "chrono_compute/runtime/backends/IDevice.h"
#include "chrono_compute/runtime/backends/cuda_hip/DriverContext.h"
#include "chrono_compute/runtime/backends/cuda_hip/DriverGraph.h"
#include "chrono_compute/runtime/backends/cuda_hip/DriverModule.h"
#include "chrono_compute/runtime/backends/cuda_hip/DriverTimestamp.h"

namespace chrono_compute {

class DriverDevice : public IDevice {
  public:
    DriverDevice(std::shared_ptr<const DriverContext> context, DeviceInfo info);

    const DeviceInfo& GetInfo() const override;
    size_t GetFreeMemory() const override;
    std::optional<MemoryPools> MeasureMemoryPools() const override;
    std::optional<std::vector<MemoryUse>> ListDriverMemory() const override;
    const std::shared_ptr<const DriverContext>& GetContext() const;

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
    std::shared_ptr<const DriverContext> m_context;
    DeviceInfo m_info;
    std::shared_ptr<DriverClock> m_clock;
    std::shared_ptr<DriverGraphSetters> m_graph_setters;
    IndexFaultRange m_index_faults = {};
};

}  // namespace chrono_compute
