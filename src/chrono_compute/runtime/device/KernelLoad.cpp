// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/device/KernelLoad.h"

#include <algorithm>
#include <chrono>
#include <utility>

#include "chrono_compute/runtime/device/DeviceState.h"

namespace chrono_compute {

HeldKernelCode::HeldKernelCode(
    const KernelCode& kernel_code,
    std::shared_ptr<const void> code_owner
)
    : code(kernel_code),
      owner(std::move(code_owner))
{
}

KernelLoad::KernelLoad(std::shared_ptr<DeviceState> device, std::vector<LoadedKernel> kernels)
    : m_device(std::move(device)),
      m_kernels(std::move(kernels))
{
}

int32_t KernelLoad::GetRemainingCount() const
{
    const auto is_remaining = [](const LoadedKernel& kernel) {
        return kernel.wait_for(std::chrono::seconds(0)) != std::future_status::ready;
    };
    return static_cast<int32_t>(std::count_if(m_kernels.begin(), m_kernels.end(), is_remaining));
}

bool KernelLoad::IsComplete() const
{
    return GetRemainingCount() == 0;
}

void KernelLoad::Synchronize() const
{
    for (const LoadedKernel& kernel : m_kernels)
        m_device->kernels.Wait(kernel);
}

}  // namespace chrono_compute
