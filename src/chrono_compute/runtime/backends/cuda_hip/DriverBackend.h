// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <memory>
#include <string>
#include <vector>

#include "chrono_compute/runtime/backends/IDevice.h"
#include "chrono_compute/runtime/backends/cuda_hip/DriverContext.h"

namespace chrono_compute {

struct DriverDeviceDesc {
    DriverTarget target;
    DeviceInfo info;
};

class DriverBackend {
  public:
    DriverBackend() = default;
    DriverBackend(
        std::shared_ptr<const DriverVendor> vendor,
        std::vector<DriverDeviceDesc> devices
    );

    const std::vector<DriverDeviceDesc>& ListDevices() const;
    const DriverDeviceDesc& FindDevice(const std::string& alias) const;
    std::shared_ptr<const DriverContext> CreateContext(const DriverDeviceDesc& device) const;

  private:
    std::shared_ptr<const DriverVendor> m_vendor;
    std::vector<DriverDeviceDesc> m_devices;
};

}  // namespace chrono_compute
