// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "chrono_compute/runtime/backends/IBuffer.h"
#include "chrono_compute/runtime/backends/ICommandList.h"
#include "chrono_compute/runtime/backends/IFence.h"
#include "chrono_compute/runtime/backends/IGraphicsPipeline.h"
#include "chrono_compute/runtime/backends/IKernel.h"
#include "chrono_compute/runtime/backends/IQueue.h"
#include "chrono_compute/runtime/backends/IRayTracing.h"
#include "chrono_compute/runtime/backends/ISampledTexture.h"
#include "chrono_compute/runtime/backends/IStorageTexture.h"
#include "chrono_compute/runtime/backends/ISwapchain.h"
#include "chrono_compute/runtime/backends/ITexture.h"
#include "chrono_compute/runtime/backends/ITimestamp.h"
#include "chrono_compute/runtime/backends/KernelCode.h"

namespace chrono_compute {

struct PciAddress {
    uint32_t domain;
    uint32_t bus;
    uint32_t device;
};

inline bool operator==(const PciAddress& first, const PciAddress& second)
{
    return first.domain == second.domain && first.bus == second.bus &&
           first.device == second.device;
}

enum class BackendKind { Vulkan, Cuda, Hip, Metal, Cpu };

struct DeviceInfo {
    static constexpr uint32_t unlimited = std::numeric_limits<uint32_t>::max();

    std::string name;
    bool is_cpu;
    bool supports_ray_tracing;
    bool has_texture_hardware;
    bool has_64_bit_compare_exchange;
    bool shares_memory;
    size_t total_memory;
    std::optional<PciAddress> pci_address;
    BackendKind backend_kind;
    std::array<uint32_t, 3> largest_group_count = {unlimited, unlimited, unlimited};
};

struct MemoryUse {
    std::string label;
    size_t size = 0;
    size_t peak_size = 0;
    size_t allocation_count = 0;
};

struct MemoryPools {
    size_t reserved_size = 0;
    size_t allocated_size = 0;
    size_t gap_count = 0;
    size_t largest_gap = 0;
};

class IDevice {
  public:
    virtual ~IDevice() = default;

    virtual const DeviceInfo& GetInfo() const = 0;
    virtual size_t GetFreeMemory() const = 0;
    virtual std::optional<MemoryPools> MeasureMemoryPools() const = 0;
    virtual std::optional<std::vector<MemoryUse>> ListDriverMemory() const = 0;

    virtual std::unique_ptr<IQueue> CreateQueue(const QueueDesc& desc) = 0;
    virtual std::unique_ptr<ICommandList> CreateCommandList(
        QueueKind kind,
        CommandListUsage usage
    ) = 0;
    virtual std::unique_ptr<IFence> CreateFence() = 0;
    virtual std::unique_ptr<ITimestamp> CreateTimestamp() = 0;

    virtual std::unique_ptr<IBuffer> CreateBuffer(const BufferDesc& desc) = 0;
    virtual std::unique_ptr<ITexture> CreateTexture(const TextureDesc& desc) = 0;
    virtual std::unique_ptr<ISampledTexture> CreateSampledTexture(
        const ITexture& texture,
        const SamplerDesc& desc
    ) = 0;
    virtual std::unique_ptr<IStorageTexture> CreateStorageTexture(const ITexture& texture) = 0;
    virtual std::unique_ptr<IKernel> CreateKernel(const KernelCode& code) = 0;
    virtual std::unique_ptr<IGraphicsPipeline> CreateGraphicsPipeline(
        const GraphicsPipelineDesc& desc
    ) = 0;
    virtual std::unique_ptr<ISwapchain> CreateSwapchain(const SwapchainDesc& desc) = 0;

    virtual void BindIndexFaults(const IBuffer& block) = 0;

    virtual IRayTracing& GetRayTracing() = 0;
};

}  // namespace chrono_compute
