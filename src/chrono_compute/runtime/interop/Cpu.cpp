// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/interop/Cpu.h"

#include "chrono_compute/runtime/backends/cpu/CpuBuffer.h"
#include "chrono_compute/runtime/core/Error.h"

namespace chrono_compute::cpu {

Buffer WrapBuffer(
    const Device& device,
    void* ptr,
    size_t size,
    const std::shared_ptr<const void>& owner
)
{
    if (device.GetBackendKind() != BackendKind::Cpu)
        throw UnsupportedError(
            "Only the 'cpu' device can use host memory, not '{}'", device.GetAlias()
        );

    const std::shared_ptr<std::byte> memory(owner, static_cast<std::byte*>(ptr));
    return Buffer(device, std::make_unique<CpuBuffer>(memory, size));
}

}  // namespace chrono_compute::cpu
