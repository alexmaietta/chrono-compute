// SPDX-License-Identifier: BSD-3-Clause

#include <chrono>
#include <cstdint>
#include <cstring>
#include <future>
#include <optional>
#include <set>
#include <string>
#include <vector>

#include <gtest/gtest.h>
#include <volk.h>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Buffer.h"
#include "chrono_compute/runtime/interop/Vulkan.h"
#include "chrono_compute/runtime/texture/Texture.h"
#include "support/DeviceTest.h"

using namespace chrono_compute;

namespace {

class INTEROP_vulkan : public DeviceTest {
  protected:
    void SetUp() override
    {
        if (GetDevice().GetBackendKind() != BackendKind::Vulkan)
            GTEST_SKIP() << "Needs a Vulkan device";
    }
};

TextureDesc DescribeColor(TextureUsage usage)
{
    return {TextureDimension::Texture2D, 2, 1, 1, 1, 1, TextureFormat::Rgba8Unorm, usage};
}

struct CreatedHandles {
    VkInstance instance = VK_NULL_HANDLE;
    VkPhysicalDevice physical_device = VK_NULL_HANDLE;
    VkDevice device = VK_NULL_HANDLE;
};

VkPhysicalDevice FindPhysicalDevice(VkInstance instance, const std::string& name)
{
    uint32_t count = 0;
    vkEnumeratePhysicalDevices(instance, &count, nullptr);
    std::vector<VkPhysicalDevice> devices(count);
    vkEnumeratePhysicalDevices(instance, &count, devices.data());

    for (VkPhysicalDevice device : devices)
    {
        VkPhysicalDeviceProperties properties;
        vkGetPhysicalDeviceProperties(device, &properties);
        if (name == properties.deviceName)
            return device;
    }
    return VK_NULL_HANDLE;
}

vulkan::DeviceHooks RecordHooks(CreatedHandles& created, const std::string& name)
{
    return {
        [&created](const VkInstanceCreateInfo& info) {
            volkInitialize();
            vkCreateInstance(&info, nullptr, &created.instance);
            volkLoadInstance(created.instance);
            return created.instance;
        },
        [&created, name](VkInstance instance) {
            created.physical_device = FindPhysicalDevice(instance, name);
            return created.physical_device;
        },
        [&created](VkPhysicalDevice physical_device, const VkDeviceCreateInfo& info) {
            vkCreateDevice(physical_device, &info, nullptr, &created.device);
            return created.device;
        },
    };
}

std::optional<Stream> TryExclusiveStream(const Device& device)
{
    try
    {
        return Stream(device, {QueueKind::Compute, 0, QueueAccess::Exclusive});
    }
    catch (const UnsupportedError&)
    {
        return std::nullopt;
    }
}

}  // namespace

TEST_F(INTEROP_vulkan, runs_work_on_a_device_its_hooks_created)
{
    CreatedHandles created;
    const Device device =
        vulkan::CreateDevice("hooked", RecordHooks(created, GetDevice().GetName()));
    const Stream stream(device);

    const vulkan::DeviceHandles handles = vulkan::GetDeviceHandles(device);
    EXPECT_EQ(Full<int32_t>({3}, 7, stream).List(stream), (std::vector<int32_t>{7, 7, 7}));
    EXPECT_EQ(handles.instance, created.instance);
    EXPECT_EQ(handles.physical_device, created.physical_device);
    EXPECT_EQ(handles.device, created.device);
    EXPECT_EQ(device.GetName(), GetDevice().GetName());
    EXPECT_EQ(chrono_compute::GetDevice("hooked"), device);
}

TEST_F(INTEROP_vulkan, rejects_an_alias_another_device_holds)
{
    CreatedHandles created;

    EXPECT_THROW(
        vulkan::CreateDevice(GetDevice().GetAlias(), RecordHooks(created, GetDevice().GetName())),
        ArgumentError
    );
}

TEST_F(INTEROP_vulkan, gives_each_exclusive_stream_a_queue_of_its_own)
{
    CreatedHandles created;
    const Device device =
        vulkan::CreateDevice("exclusive", RecordHooks(created, GetDevice().GetName()));
    std::set<VkQueue> queues = {vulkan::GetQueueHandle(device.GetStream()).queue};

    constexpr size_t stream_limit = 64;
    std::vector<Stream> exclusives;
    while (exclusives.size() < stream_limit)
    {
        std::optional<Stream> exclusive = TryExclusiveStream(device);
        if (!exclusive)
            break;
        EXPECT_EQ(exclusive->GetQueueAccess(), QueueAccess::Exclusive);
        EXPECT_TRUE(queues.insert(vulkan::GetQueueHandle(*exclusive).queue).second);
        exclusives.push_back(*exclusive);
    }

    EXPECT_LT(exclusives.size(), stream_limit);
}

TEST_F(INTEROP_vulkan, keeps_shared_streams_off_an_exclusive_queue)
{
    CreatedHandles created;
    const Device device =
        vulkan::CreateDevice("shared", RecordHooks(created, GetDevice().GetName()));
    const std::optional<Stream> exclusive = TryExclusiveStream(device);
    if (!exclusive)
        GTEST_SKIP() << "Needs a second compute queue";

    constexpr int shared_count = 4;
    for (int index = 0; index < shared_count; ++index)
    {
        const Stream shared(device);
        EXPECT_NE(vulkan::GetQueueHandle(shared).queue, vulkan::GetQueueHandle(*exclusive).queue);
    }
}

TEST_F(INTEROP_vulkan, holds_back_submissions_while_the_queue_is_locked)
{
    const Stream stream(GetDevice());
    std::future<void> work;
    {
        const vulkan::QueueLock lock(stream);
        work = std::async(std::launch::async, [&stream] {
            Zeros<int32_t>({4}, stream);
            stream.Synchronize();
        });

        EXPECT_EQ(work.wait_for(std::chrono::milliseconds(20)), std::future_status::timeout);
    }
    work.get();
}

TEST_F(INTEROP_vulkan, copies_through_a_wrapped_texture)
{
    const Texture2D owned(GetStream(), {2, 1, 1, 4, ScalarType::UInt8});
    const Texture wrapped = vulkan::WrapTexture(
        GetDevice(),
        vulkan::GetTextureHandle(owned),
        DescribeColor(owned.GetUsage()),
        VK_IMAGE_LAYOUT_GENERAL
    );
    const AnyArray texels(
        Array<uint8_t>({1, 2, 3, 4, 5, 6, 7, 8}, GetStream()).GetBuffer(),
        dtype_for<uint8_t>,
        {1, 2, 4}
    );
    const AnyArray copied = Zeros({1, 2, 4}, dtype_for<uint8_t>, GetStream());

    wrapped.CopyFrom(texels, GetStream());
    wrapped.CopyTo(copied, GetStream());

    EXPECT_EQ(
        Array<uint8_t>(copied.GetBuffer(), {8}).List(GetStream()),
        (std::vector<uint8_t>{1, 2, 3, 4, 5, 6, 7, 8})
    );
    EXPECT_EQ(vulkan::GetTextureHandle(wrapped), vulkan::GetTextureHandle(owned));
}

TEST_F(INTEROP_vulkan, rejects_copies_a_wrapped_textures_usage_forbids)
{
    const Texture2D owned(GetStream(), {2, 1, 1, 4, ScalarType::UInt8});
    const Texture sampled_only = vulkan::WrapTexture(
        GetDevice(),
        vulkan::GetTextureHandle(owned),
        DescribeColor(TextureUsage::Sampled),
        VK_IMAGE_LAYOUT_GENERAL
    );
    const AnyArray texels = Zeros({1, 2, 4}, dtype_for<uint8_t>, GetStream());

    EXPECT_THROW(sampled_only.CopyFrom(texels, GetStream()), ArgumentError);
    EXPECT_THROW(sampled_only.CopyTo(texels, GetStream()), ArgumentError);
}

TEST_F(INTEROP_vulkan, rejects_wrapping_a_missing_image)
{
    EXPECT_THROW(
        vulkan::WrapTexture(
            GetDevice(),
            VK_NULL_HANDLE,
            DescribeColor(TextureUsage::Sampled),
            VK_IMAGE_LAYOUT_GENERAL
        ),
        ArgumentError
    );
}
