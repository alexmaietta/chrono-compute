// SPDX-License-Identifier: BSD-3-Clause
#include <algorithm>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/device/device.h"
#include "chrono_compute/util/error.h"
#include "support/backends.h"
#include "support/support.h"

namespace chrono_compute::device {
namespace {

constexpr uint32_t kMinimumParamBytes = 128;

using Devices = test::BackendTest;

CHRONO_COMPUTE_INSTANTIATE_BACKEND_TESTS(Devices);

TEST_P(Devices, CreatesOnTheRequestedBackend) {
    const Ref<Device> device = GetDevice();
    EXPECT_EQ(device->Adapter().backend, GetParam());
    EXPECT_EQ(device->Has(Feature::HostMemoryAccess),
              device->Adapter().features.Has(Feature::HostMemoryAccess));
}

TEST(Device, PicksTheAdapterByAliasOrName) {
    DeviceDesc desc;
    desc.adapter = "cpu";
    EXPECT_EQ(Device::Create(desc)->Adapter().alias, "cpu");

    desc.adapter = "Host CPU";
    EXPECT_EQ(Device::Create(desc)->Adapter().alias, "cpu");

    desc.adapter = "missing";
    EXPECT_THROW(Device::Create(desc), util::UnsupportedError);
}

TEST(Device, ReadsTheBackendFromTheEnvironment) {
    {
        const test::ScopedEnvironment chosen("CHRONO_COMPUTE_BACKEND", "cpu");
        EXPECT_EQ(Device::Create()->Adapter().backend, Backend::Cpu);
    }

    const test::ScopedEnvironment unknown("CHRONO_COMPUTE_BACKEND", "abacus");
    EXPECT_THROW(Device::Create(), util::Error);
}

TEST_P(Devices, HidesWithheldFeatures) {
    DeviceDesc desc;
    desc.withheld = GetDevice()->Adapter().features;

    const Ref<Device> device = CreateDevice(desc);

    EXPECT_EQ(device->Adapter().features, desc.withheld);
    for (size_t feature = 0; feature < kFeatureCount; ++feature) {
        EXPECT_FALSE(device->Has(Feature(feature))) << FeatureName(Feature(feature));
    }
}

TEST_P(Devices, ReportGroupWaveAndParamLimits) {
    const Limits& limits = GetDevice()->Adapter().limits;

    EXPECT_GE(limits.maxParamBytes, kMinimumParamBytes);
    EXPECT_GT(limits.maxGroupThreads, 0u);
    ASSERT_FALSE(limits.waveSizes.empty());
    EXPECT_TRUE(std::is_sorted(limits.waveSizes.begin(), limits.waveSizes.end()));
}

TEST_P(Devices, GetSharesOneDevicePerAdapter) {
    const Ref<Device> shared = Device::Get(GetParam());
    EXPECT_EQ(Device::Get(GetParam()), shared);
    EXPECT_EQ(Device::Get(GetParam(), shared->Adapter().alias), shared);
    EXPECT_EQ(Device::Get(GetParam(), shared->Adapter().name), shared);
    EXPECT_NE(CreateDevice(), shared);
}

TEST_P(Devices, GetQueueReturnsTheDefaultAndCreateQueueAnother) {
    const Ref<Device> device = GetDevice();
    CommandQueue& compute = device->GetQueue();
    EXPECT_EQ(&device->GetQueue(QueueKind::Compute), &compute);
    EXPECT_NE(&device->CreateQueue(), &compute);

    CommandQueue& copy = device->GetQueue(QueueKind::Copy);
    EXPECT_EQ(copy.Kind(), QueueKind::Copy);
    EXPECT_EQ(&copy.GetDevice(), device.Get());
}

TEST_P(Devices, CreatesBuffersHoldingValues) {
    const Ref<Device> device = GetDevice();
    const std::vector<float> values = {1.5f, -2.0f};

    const Ref<Buffer> buffer = device->CreateBuffer(values, "values");

    EXPECT_EQ(buffer->Label(), "values");
    EXPECT_EQ(device->GetQueue().ReadAsync(buffer->All()).Values<float>(), values);
}

TEST_P(Devices, BuffersKeepTheirDeviceAlive) {
    Ref<Device> device = GetDevice();
    const Ref<Buffer> buffer = device->CreateBuffer({4});
    device.Reset();

    const std::vector<uint32_t> written = {7};
    CommandQueue& queue = buffer->GetDevice().GetQueue();
    queue.Write(buffer->All(), written);
    EXPECT_EQ(queue.ReadAsync(buffer->All()).Values<uint32_t>(), written);
}

TEST_P(Devices, CountsAllocatedMemory) {
    const Ref<Device> device = CreateDevice();
    Ref<Buffer> buffer = device->CreateBuffer({1000});
    EXPECT_EQ(device->MemoryUsage().allocatedBytes, 1000u);
    EXPECT_EQ(device->MemoryUsage().allocations, 1u);

    buffer.Reset();
    const MemoryStats released = device->MemoryUsage();
    EXPECT_EQ(released.allocatedBytes, 0u);
    EXPECT_EQ(released.peakBytes, 1000u);
}

TEST_P(Devices, RejectsBuffersLargerThanTheAdapterAllows) {
    const Ref<Device> device = GetDevice();
    const uint64_t tooLarge = device->Adapter().limits.maxBufferBytes + 1;
    EXPECT_THROW(device->CreateBuffer({tooLarge}), util::OutOfMemoryError);
}

} // namespace
} // namespace chrono_compute::device
