// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/metal/MetalBackend.h"

#include <Metal/Metal.hpp>

#include "chrono_compute/runtime/backends/metal/MetalContext.h"
#include "chrono_compute/runtime/backends/metal/MetalDevice.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/core/Logger.h"

namespace chrono_compute {

namespace {

constexpr const char* alias_prefix = "metal:";

struct MetalDeviceDesc {
    std::string alias;
    NS::SharedPtr<MTL::Device> device;
    DeviceInfo info;
};

DeviceInfo DescribeDevice(MTL::Device& device)
{
    DeviceInfo info = {};
    info.name = device.name()->utf8String();
    info.total_memory = device.recommendedMaxWorkingSetSize();
    info.backend_kind = BackendKind::Metal;
    info.supports_ray_tracing = device.supportsRaytracing();
    info.has_texture_hardware = true;
    return info;
}

std::vector<MetalDeviceDesc> FindDevices()
{
    const MetalPool pool;
    const NS::SharedPtr<NS::Array> devices = NS::TransferPtr(MTL::CopyAllDevices());

    std::vector<MetalDeviceDesc> found;
    for (NS::UInteger index = 0; index < devices->count(); ++index)
    {
        auto* device = devices->object<MTL::Device>(index);
        if (!device->supportsFamily(MTL::GPUFamilyMetal4))
        {
            LogDebug("{} is left out, it does not support Metal 4", device->name()->utf8String());
            continue;
        }

        const std::string alias = alias_prefix + std::to_string(found.size());
        found.push_back({alias, NS::RetainPtr(device), DescribeDevice(*device)});
    }
    return found;
}

const std::vector<MetalDeviceDesc>& ListDescriptions()
{
    static const std::vector<MetalDeviceDesc> devices = FindDevices();
    return devices;
}

const MetalDeviceDesc& FindDescription(const std::string& alias)
{
    for (const MetalDeviceDesc& device : ListDescriptions())
    {
        if (device.alias == alias)
            return device;
    }
    throw ArgumentError("There is no Metal device {}", alias);
}

}  // namespace

bool IsMetalDevice(const std::string& alias)
{
    return alias.rfind(alias_prefix, 0) == 0;
}

std::vector<std::string> ListMetalDevices()
{
    std::vector<std::string> aliases;
    for (const MetalDeviceDesc& device : ListDescriptions())
        aliases.push_back(device.alias);
    return aliases;
}

const DeviceInfo& DescribeMetalDevice(const std::string& alias)
{
    return FindDescription(alias).info;
}

std::unique_ptr<IDevice> CreateMetalDevice(const std::string& alias)
{
    const MetalDeviceDesc& device = FindDescription(alias);
    return std::make_unique<MetalDevice>(
        std::make_shared<const MetalContext>(device.alias, device.device), device.info
    );
}

}  // namespace chrono_compute
