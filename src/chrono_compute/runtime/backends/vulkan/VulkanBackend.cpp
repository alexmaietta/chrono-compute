// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/vulkan/VulkanBackend.h"

#include <algorithm>
#include <iterator>
#include <optional>
#include <string>
#include <utility>

#include "chrono_compute/runtime/backends/vulkan/VulkanDevice.h"
#include "chrono_compute/runtime/backends/vulkan/VulkanRequirements.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/core/Logger.h"

namespace chrono_compute {

namespace {

struct Candidate {
    VkPhysicalDevice device;
    VulkanQueueFamilies queue_families;
};

int RankDeviceType(VkPhysicalDevice device)
{
    constexpr VkPhysicalDeviceType preferred_types[] = {
        VK_PHYSICAL_DEVICE_TYPE_DISCRETE_GPU,
        VK_PHYSICAL_DEVICE_TYPE_INTEGRATED_GPU,
        VK_PHYSICAL_DEVICE_TYPE_VIRTUAL_GPU,
        VK_PHYSICAL_DEVICE_TYPE_CPU,
    };

    const VkPhysicalDeviceType type = ReadProperties(device).deviceType;
    const auto found = std::find(std::begin(preferred_types), std::end(preferred_types), type);
    return static_cast<int>(std::distance(std::begin(preferred_types), found));
}

std::vector<Candidate> ListCandidates(const VulkanInstance& instance)
{
    std::vector<Candidate> candidates;
    for (VkPhysicalDevice device : instance.ListPhysicalDevices())
    {
        const std::optional<VulkanQueueFamilies> queue_families = ChooseQueueFamilies(device);
        if (queue_families && MeetsRequirements(device))
            candidates.push_back({device, *queue_families});
    }
    return candidates;
}

struct DeviceListing {
    std::vector<std::string> aliases;
    std::vector<DeviceInfo> infos;
    std::optional<std::string> preferred;
    std::optional<std::string> problem;
};

DeviceListing ListAvailableDevices()
{
    const VulkanInstance instance;
    const std::vector<Candidate> candidates = ListCandidates(instance);

    DeviceListing listing;
    for (size_t ordinal = 0; ordinal < candidates.size(); ++ordinal)
    {
        listing.aliases.push_back("vulkan:" + std::to_string(ordinal));
        listing.infos.push_back(DescribeDevice(candidates[ordinal].device));
    }

    const auto preferred = std::min_element(
        candidates.begin(), candidates.end(), [](const Candidate& first, const Candidate& second) {
            return RankDeviceType(first.device) < RankDeviceType(second.device);
        }
    );
    if (preferred != candidates.end())
        listing.preferred = listing.aliases[std::distance(candidates.begin(), preferred)];

    return listing;
}

DeviceListing ListDevices()
{
    try
    {
        return ListAvailableDevices();
    }
    catch (const DriverError& error)
    {
        LogDebug("Vulkan is not available, {}", error.what());

        DeviceListing listing;
        listing.problem = error.what();
        return listing;
    }
}

const DeviceListing& GetDeviceListing()
{
    static const DeviceListing listing = ListDevices();
    return listing;
}

size_t FindOrdinal(const std::string& alias)
{
    const DeviceListing& listing = GetDeviceListing();
    if (listing.problem)
        throw ArgumentError(
            "No device is called {}, and Vulkan is not available, {}", alias, *listing.problem
        );

    const std::vector<std::string>& aliases = listing.aliases;
    const auto found = std::find(aliases.begin(), aliases.end(), alias);
    if (found == aliases.end())
        throw ArgumentError("No device is called {}", alias);

    return std::distance(aliases.begin(), found);
}

}  // namespace

const std::vector<std::string>& ListVulkanDevices()
{
    return GetDeviceListing().aliases;
}

const std::string& ChoosePreferredVulkanDevice()
{
    const DeviceListing& listing = GetDeviceListing();
    if (!listing.preferred)
        throw UnsupportedError(
            "No Vulkan 1.3 device supports the compute, atomic and conditional dispatch features "
            "needed"
        );
    return *listing.preferred;
}

const DeviceInfo& DescribeVulkanDevice(const std::string& alias)
{
    return GetDeviceListing().infos[FindOrdinal(alias)];
}

std::unique_ptr<IDevice> CreateVulkanDevice(const std::string& alias)
{
    const size_t ordinal = FindOrdinal(alias);
    auto instance = std::make_shared<const VulkanInstance>();
    const Candidate candidate = ListCandidates(*instance)[ordinal];

    auto context = std::make_shared<const VulkanContext>(
        std::move(instance),
        VulkanDeviceSetup{candidate.device, candidate.queue_families, CreateDeviceHandle}
    );
    return std::make_unique<VulkanDevice>(std::move(context), DescribeVulkanDevice(alias));
}

}  // namespace chrono_compute
