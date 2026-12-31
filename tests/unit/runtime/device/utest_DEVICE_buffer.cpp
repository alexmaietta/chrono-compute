// SPDX-License-Identifier: BSD-3-Clause

#include <cstdint>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Buffer.h"
#include "chrono_compute/runtime/device/Capture.h"
#include "chrono_compute/runtime/device/Device.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "support/DeviceTest.h"
#include "support/ForwardingDevice.h"

using namespace chrono_compute;

using DEVICE_buffer = DeviceTest;

namespace {

class CrowdedDevice : public ForwardingDevice {
  public:
    using ForwardingDevice::ForwardingDevice;

    void FailBuffers(int count)
    {
        m_failure_count = count;
    }

    std::unique_ptr<IBuffer> CreateBuffer(const BufferDesc& desc) override
    {
        if (m_failure_count > 0)
        {
            --m_failure_count;
            throw OutOfMemoryError("Creating a buffer failed");
        }
        return ForwardingDevice::CreateBuffer(desc);
    }

  private:
    int m_failure_count = 0;
};

}  // namespace

TEST_F(DEVICE_buffer, fills_an_unaligned_range_without_touching_its_neighbours)
{
    const Buffer buffer(GetDevice(), 8);
    const std::vector<uint8_t> background(8, 0xff);
    const uint8_t value = 7;

    buffer.Write(0, background.data(), background.size(), GetStream());
    buffer.Fill(1, 5, &value, sizeof(value), GetStream());

    std::vector<uint8_t> bytes(8);
    buffer.Read(0, bytes.data(), bytes.size(), GetStream());
    EXPECT_EQ(bytes, (std::vector<uint8_t>{0xff, 7, 7, 7, 7, 7, 0xff, 0xff}));
}

TEST_F(DEVICE_buffer, holds_zero_bytes)
{
    const Buffer buffer(GetDevice(), 0);
    const uint32_t value = 1;

    EXPECT_EQ(buffer.GetSize(), 0u);
    buffer.Fill(0, 0, &value, sizeof(value), GetStream());
    buffer.Write(0, &value, 0, GetStream());
}

TEST_F(DEVICE_buffer, rejects_fills_outside_the_buffer)
{
    const Buffer buffer(GetDevice(), 4);
    const uint8_t value = 1;

    EXPECT_THROW(buffer.Fill(2, 3, &value, sizeof(value), GetStream()), ArgumentError);
}

TEST_F(DEVICE_buffer, copies_between_devices)
{
    const std::vector<Device> devices = GetDevices();
    if (devices.size() < 2)
        GTEST_SKIP() << "Needs a second device";

    const std::vector<uint32_t> values = {1, 2, 3, 4};
    const size_t size = values.size() * sizeof(uint32_t);
    const Buffer source(devices[0], size);
    const Buffer target(devices[1], size);
    source.Write(0, values.data(), size, devices[0].GetStream());

    target.CopyFrom(source, sizeof(uint32_t), 0, size - sizeof(uint32_t), devices[1].GetStream());

    std::vector<uint32_t> copied(values.size());
    target.Read(0, copied.data(), size, devices[1].GetStream());
    EXPECT_EQ(copied, (std::vector<uint32_t>{2, 3, 4, 0}));
}

TEST_F(DEVICE_buffer, orders_copies_between_devices_with_work_on_both)
{
    const std::vector<Device> devices = GetDevices();
    if (devices.size() < 2)
        GTEST_SKIP() << "Needs a second device";

    constexpr uint32_t value_count = 1u << 22;
    constexpr uint32_t last_value = 40;
    constexpr uint32_t later_value = 99;
    const size_t size = value_count * sizeof(uint32_t);
    for (const bool is_reversed : {false, true})
    {
        const Stream from = devices[is_reversed ? 1 : 0].GetStream();
        const Stream to = devices[is_reversed ? 0 : 1].GetStream();
        const Buffer source(from.GetDevice(), size);
        const Buffer target(to.GetDevice(), size);

        for (uint32_t value = 0; value <= last_value; ++value)
        {
            source.Fill(0, size, &value, sizeof(value), from);
            target.Fill(0, size, &later_value, sizeof(later_value), to);
        }
        target.CopyFrom(source, 0, 0, size, to);
        source.Fill(0, size, &later_value, sizeof(later_value), from);

        std::vector<uint32_t> copied(value_count);
        target.Read(0, copied.data(), size, to);
        EXPECT_EQ(copied, std::vector<uint32_t>(value_count, last_value));
    }
}

TEST_F(DEVICE_buffer, rejects_capturing_a_copy_between_devices)
{
    const std::vector<Device> devices = GetDevices();
    if (devices.size() < 2)
        GTEST_SKIP() << "Needs a second device";

    const Buffer source(devices[0], sizeof(uint32_t));
    const Buffer target(devices[1], sizeof(uint32_t));
    const Stream stream(devices[1]);

    CaptureBegin(stream);
    EXPECT_THROW(target.CopyFrom(source, 0, 0, sizeof(uint32_t), stream), UnsupportedError);
    CaptureEnd(stream);
}

TEST_F(DEVICE_buffer, reports_what_holds_the_memory_of_a_full_device)
{
    auto backend = std::make_unique<CrowdedDevice>(GetDevice().GetAlias());
    CrowdedDevice& crowded = *backend;
    const Device device = RegisterDevice("crowded", std::move(backend));
    const ScopedMemoryLabel label("terrain");
    const Buffer held(device, 4);
    crowded.FailBuffers(2);

    try
    {
        const Buffer refused(device, 4);
        FAIL() << "The full device gave out a buffer";
    }
    catch (const OutOfMemoryError& error)
    {
        EXPECT_THAT(error.what(), ::testing::HasSubstr("terrain"));
    }
}

TEST_F(DEVICE_buffer, releases_retired_memory_before_giving_up_on_a_full_device)
{
    auto backend = std::make_unique<CrowdedDevice>(GetDevice().GetAlias());
    CrowdedDevice& crowded = *backend;
    const Device device = RegisterDevice("crowded", std::move(backend));
    auto retired = std::make_shared<int>(0);
    const std::weak_ptr<int> watched = retired;
    device.RetireResource(std::move(retired));

    crowded.FailBuffers(1);
    const Buffer buffer(device, 4);

    EXPECT_EQ(buffer.GetSize(), 4u);
    EXPECT_TRUE(watched.expired());
}
