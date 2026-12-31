// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <mutex>
#include <optional>
#include <vector>

#include "chrono_compute/runtime/backends/cuda_hip/DriverBackend.h"
#include "chrono_compute/runtime/backends/cuda_hip/DriverInterop.h"
#include "chrono_compute/runtime/backends/cuda_hip/DriverOrder.h"
#include "chrono_compute/runtime/device/Buffer.h"
#include "chrono_compute/runtime/device/Device.h"
#include "chrono_compute/runtime/device/Stream.h"

namespace chrono_compute {

struct BufferPosition {
    Buffer buffer;
    size_t offset;
};

class SharedMappings {
  public:
    void Add(const Buffer& buffer, uint64_t address);
    std::optional<BufferPosition> Find(uint64_t address) const;

  private:
    struct Mapping {
        uint64_t address;
        size_t size;
        std::weak_ptr<BufferState> buffer;
    };

    mutable std::mutex m_mutex;
    std::vector<Mapping> m_mappings;
};

struct GpuSharing {
    explicit GpuSharing(const Device& device);

    std::shared_ptr<const DriverContext> context;
    std::unique_ptr<IDriverOrder> order;
    std::shared_ptr<void> copy_stream;
    std::shared_ptr<DriverReleaseQueue> releases;
    SharedMappings mappings;
};

struct SharedDriver {
    const DriverBackend* backend;
    const DriverDeviceDesc* device;
};

bool RunsOnDriver(const Device& device);
std::optional<SharedDriver> FindSharedDriver(const Device& device);
GpuSharing& GetGpuSharing(const Device& device);
std::shared_ptr<const DriverMappedMemory> MapBuffer(const Buffer& buffer);

bool ShareGpu(const Device& first, const Device& second);
void CopyOnSharedGpu(
    const BufferPosition& source,
    const BufferPosition& target,
    size_t size,
    const Stream& target_stream
);

}  // namespace chrono_compute
