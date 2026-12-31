// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <memory>
#include <string>
#include <vector>

#include "chrono_compute/runtime/backends/IDevice.h"

namespace chrono_compute {

bool IsMetalDevice(const std::string& alias);
std::vector<std::string> ListMetalDevices();
const DeviceInfo& DescribeMetalDevice(const std::string& alias);
std::unique_ptr<IDevice> CreateMetalDevice(const std::string& alias);

}  // namespace chrono_compute
