// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <memory>
#include <string>
#include <vector>

#include "chrono_compute/runtime/backends/IDevice.h"

namespace chrono_compute {

const std::vector<std::string>& ListBackendDevices();
const std::string& ChoosePreferredBackendDevice();
std::string ResolveDeviceAlias(const std::string& alias);
const DeviceInfo& DescribeBackendDevice(const std::string& alias);
std::unique_ptr<IDevice> CreateBackendDevice(const std::string& alias);

}  // namespace chrono_compute
