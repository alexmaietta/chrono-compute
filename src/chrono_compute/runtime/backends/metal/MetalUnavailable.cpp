// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/metal/MetalBackend.h"
#include "chrono_compute/runtime/core/Error.h"

namespace chrono_compute {

bool IsMetalDevice(const std::string&)
{
    return false;
}

std::vector<std::string> ListMetalDevices()
{
    return {};
}

const DeviceInfo& DescribeMetalDevice(const std::string& alias)
{
    throw UnsupportedError("{} needs macOS, Metal is not available here", alias);
}

std::unique_ptr<IDevice> CreateMetalDevice(const std::string& alias)
{
    throw UnsupportedError("{} needs macOS, Metal is not available here", alias);
}

}  // namespace chrono_compute
