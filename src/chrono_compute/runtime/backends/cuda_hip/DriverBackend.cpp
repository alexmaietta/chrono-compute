// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/cuda_hip/DriverBackend.h"

#include <algorithm>
#include <utility>

#include "chrono_compute/runtime/core/Error.h"

namespace chrono_compute {

DriverBackend::DriverBackend(
    std::shared_ptr<const DriverVendor> vendor,
    std::vector<DriverDeviceDesc> devices
)
    : m_vendor(std::move(vendor)),
      m_devices(std::move(devices))
{
}

const std::vector<DriverDeviceDesc>& DriverBackend::ListDevices() const
{
    return m_devices;
}

const DriverDeviceDesc& DriverBackend::FindDevice(const std::string& alias) const
{
    const auto found =
        std::find_if(m_devices.begin(), m_devices.end(), [&](const DriverDeviceDesc& device) {
            return device.target.alias == alias;
        });
    if (found == m_devices.end())
        throw ArgumentError("No device is called {}", alias);
    return *found;
}

std::shared_ptr<const DriverContext> DriverBackend::CreateContext(
    const DriverDeviceDesc& device
) const
{
    return std::make_shared<const DriverContext>(m_vendor, device.target);
}

}  // namespace chrono_compute
