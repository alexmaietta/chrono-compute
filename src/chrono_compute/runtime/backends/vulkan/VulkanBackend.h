// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <memory>
#include <string>
#include <vector>

#include "chrono_compute/runtime/backends/IDevice.h"

namespace chrono_compute {

const std::vector<std::string>& ListVulkanDevices();
const std::string& ChoosePreferredVulkanDevice();
const DeviceInfo& DescribeVulkanDevice(const std::string& alias);
std::unique_ptr<IDevice> CreateVulkanDevice(const std::string& alias);

}  // namespace chrono_compute
