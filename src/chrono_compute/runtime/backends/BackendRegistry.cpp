// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/BackendRegistry.h"

#include <algorithm>

#include "chrono_compute/runtime/backends/cpu/CpuBackend.h"
#include "chrono_compute/runtime/backends/cuda_hip/CudaBackend.h"
#include "chrono_compute/runtime/backends/cuda_hip/DriverDevice.h"
#include "chrono_compute/runtime/backends/cuda_hip/HipBackend.h"
#include "chrono_compute/runtime/backends/metal/MetalBackend.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanBackend.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/core/Logger.h"

namespace chrono_compute {

namespace {

const DriverBackend* FindDriverBackend(const std::string& alias)
{
    if (alias.rfind("cuda:", 0) == 0)
        return &GetCudaBackend();
    if (alias.rfind("hip:", 0) == 0)
        return &GetHipBackend();
    return nullptr;
}

bool IsVulkanDevice(const std::string& alias)
{
    return !FindDriverBackend(alias) && !IsMetalDevice(alias) && alias != cpu_alias;
}

std::vector<std::string> ListDevices()
{
    std::vector<std::string> aliases = ListMetalDevices();
    try
    {
        const std::vector<std::string> vulkan = ListVulkanDevices();
        aliases.insert(aliases.end(), vulkan.begin(), vulkan.end());
    }
    catch (const DriverError& error)
    {
        LogDebug("Vulkan is not available, {}", error.what());
    }

    for (const DriverBackend* backend : {&GetCudaBackend(), &GetHipBackend()})
    {
        for (const DriverDeviceDesc& device : backend->ListDevices())
            aliases.push_back(device.target.alias);
    }
    aliases.push_back(cpu_alias);
    return aliases;
}

}  // namespace

const std::vector<std::string>& ListBackendDevices()
{
    static const std::vector<std::string> aliases = ListDevices();
    return aliases;
}

const std::string& ChoosePreferredBackendDevice()
{
    const std::vector<std::string>& aliases = ListBackendDevices();
    const bool prefers_first = !IsVulkanDevice(aliases.front());
    return prefers_first ? aliases.front() : ChoosePreferredVulkanDevice();
}

std::string ResolveDeviceAlias(const std::string& alias)
{
    const std::string backend_prefix = alias + ":";
    const std::vector<std::string>& aliases = ListBackendDevices();
    const auto found = std::find_if(aliases.begin(), aliases.end(), [&](const std::string& listed) {
        return listed == alias || listed.rfind(backend_prefix, 0) == 0;
    });
    return found == aliases.end() ? alias : *found;
}

const DeviceInfo& DescribeBackendDevice(const std::string& alias)
{
    if (const DriverBackend* backend = FindDriverBackend(alias))
        return backend->FindDevice(alias).info;
    if (alias == cpu_alias)
        return DescribeCpuDevice();
    return IsMetalDevice(alias) ? DescribeMetalDevice(alias) : DescribeVulkanDevice(alias);
}

std::unique_ptr<IDevice> CreateBackendDevice(const std::string& alias)
{
    if (alias == cpu_alias)
        return CreateCpuDevice();

    const DriverBackend* backend = FindDriverBackend(alias);
    if (!backend)
        return IsMetalDevice(alias) ? CreateMetalDevice(alias) : CreateVulkanDevice(alias);

    const DriverDeviceDesc& device = backend->FindDevice(alias);
    return std::make_unique<DriverDevice>(backend->CreateContext(device), device.info);
}

}  // namespace chrono_compute
