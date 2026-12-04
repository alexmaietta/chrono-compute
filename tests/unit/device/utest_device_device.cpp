// SPDX-License-Identifier: BSD-3-Clause
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/device/device.h"
#include "chrono_compute/util/error.h"
#include "support/support.h"

namespace chrono_compute::device {
namespace {

TEST(Device, CreatesOnTheRequestedBackend) {
    const Ref<Device> device = Device::Create({Backend::Cpu});
    EXPECT_EQ(device->Adapter().backend, Backend::Cpu);
    EXPECT_TRUE(device->Has(Feature::HostMemoryAccess));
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

TEST(Device, HidesWithheldFeatures) {
    DeviceDesc desc;
    desc.backend = Backend::Cpu;
    desc.withheld = {Feature::HostMemoryAccess};
    const Ref<Device> device = Device::Create(desc);

    EXPECT_FALSE(device->Has(Feature::HostMemoryAccess));
    EXPECT_TRUE(device->Adapter().features.Has(Feature::HostMemoryAccess));
}

TEST(Device, GetSharesOneDevicePerAdapter) {
    const Ref<Device> shared = Device::Get(Backend::Cpu);
    EXPECT_EQ(Device::Get(Backend::Cpu), shared);
    EXPECT_EQ(Device::Get(Backend::Cpu, shared->Adapter().alias), shared);
    EXPECT_EQ(Device::Get(Backend::Cpu, shared->Adapter().name), shared);
    EXPECT_NE(Device::Create({Backend::Cpu}), shared);
}

TEST(Device, GetQueueReturnsTheDefaultAndCreateQueueAnother) {
    const Ref<Device> device = Device::Create({Backend::Cpu});
    CommandQueue& compute = device->GetQueue();
    EXPECT_EQ(&device->GetQueue(QueueKind::Compute), &compute);
    EXPECT_NE(&device->CreateQueue(), &compute);

    CommandQueue& copy = device->GetQueue(QueueKind::Copy);
    EXPECT_EQ(copy.Kind(), QueueKind::Copy);
    EXPECT_EQ(&copy.GetDevice(), device.Get());
}

TEST(Device, CreatesBuffersHoldingValues) {
    const Ref<Device> device = Device::Create({Backend::Cpu});
    const std::vector<float> values = {1.5f, -2.0f};

    const Ref<Buffer> buffer = device->CreateBuffer(values, "values");

    EXPECT_EQ(buffer->Label(), "values");
    EXPECT_EQ(device->GetQueue().ReadAsync(buffer->All()).Values<float>(), values);
}

TEST(Device, BuffersKeepTheirDeviceAlive) {
    Ref<Device> device = Device::Create({Backend::Cpu});
    const Ref<Buffer> buffer = device->CreateBuffer({4});
    device.Reset();

    const std::vector<uint32_t> written = {7};
    CommandQueue& queue = buffer->GetDevice().GetQueue();
    queue.Write(buffer->All(), written);
    EXPECT_EQ(queue.ReadAsync(buffer->All()).Values<uint32_t>(), written);
}

TEST(Device, CountsAllocatedMemory) {
    const Ref<Device> device = Device::Create({Backend::Cpu});
    Ref<Buffer> buffer = device->CreateBuffer({1000});
    EXPECT_EQ(device->MemoryUsage().allocatedBytes, 1000u);
    EXPECT_EQ(device->MemoryUsage().allocations, 1u);

    buffer.Reset();
    const MemoryStats released = device->MemoryUsage();
    EXPECT_EQ(released.allocatedBytes, 0u);
    EXPECT_EQ(released.peakBytes, 1000u);
}

TEST(Device, RejectsBuffersLargerThanTheAdapterAllows) {
    const Ref<Device> device = Device::Create({Backend::Cpu});
    const uint64_t tooLarge = device->Adapter().limits.maxBufferBytes + 1;
    EXPECT_THROW(device->CreateBuffer({tooLarge}), util::OutOfMemoryError);
}

} // namespace
} // namespace chrono_compute::device
