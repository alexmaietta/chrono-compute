// SPDX-License-Identifier: BSD-3-Clause
#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/device/runtime.h"

namespace chrono_compute::device {
namespace {

TEST(Runtime, CurrentDeviceDefaultsToTheSharedDevice) {
    const ScopedDevice reset(nullptr);
    EXPECT_EQ(&CurrentDevice(), Device::Get().Get());
}

TEST(Runtime, ScopedDeviceRestoresTheOuterDevice) {
    const Ref<Device> outer = Device::Create({Backend::Cpu});
    const ScopedDevice outerScope(outer);
    {
        const Ref<Device> inner = Device::Create({Backend::Cpu});
        const ScopedDevice innerScope(inner);
        EXPECT_EQ(&CurrentDevice(), inner.Get());
        EXPECT_EQ(&CurrentQueue(), &inner->GetQueue());
    }
    EXPECT_EQ(&CurrentDevice(), outer.Get());
}

TEST(Runtime, ScopedQueueRoutesWork) {
    const Ref<Device> device = Device::Create({Backend::Cpu});
    const ScopedDevice scope(device);
    CommandQueue& side = device->CreateQueue();
    {
        const ScopedQueue routed(side);
        EXPECT_EQ(&Mark().Queue(), &side);
    }
    EXPECT_EQ(&CurrentQueue(), &device->GetQueue());
}

TEST(Runtime, ScopedQueueMakesItsDeviceCurrent) {
    const Ref<Device> outer = Device::Create({Backend::Cpu});
    const ScopedDevice scope(outer);
    {
        const Ref<Device> inner = Device::Create({Backend::Cpu});
        const ScopedQueue routed(inner->CreateQueue());
        EXPECT_EQ(&CurrentDevice(), inner.Get());
    }
    EXPECT_EQ(&CurrentDevice(), outer.Get());
}

TEST(Runtime, FreeFunctionsRunOnTheBuffersDevice) {
    const ScopedDevice scope(Device::Create({Backend::Cpu}));
    const Ref<Device> other = Device::Create({Backend::Cpu});
    const Ref<Buffer> buffer = other->CreateBuffer({4});

    EXPECT_EQ(&Fill(buffer->All(), 7).Queue(), &other->GetQueue());
    EXPECT_EQ(Read<uint32_t>(buffer->All()), std::vector<uint32_t>{7});
}

TEST(Runtime, SelectsTheCurrentQueueOnlyForItsOwnDevice) {
    const Ref<Device> device = Device::Create({Backend::Cpu});
    const Ref<Device> other = Device::Create({Backend::Cpu});
    CommandQueue& copies = device->GetQueue(QueueKind::Copy);
    const ScopedQueue scope(copies);

    EXPECT_EQ(&SelectQueue(device->CreateBuffer({4})->All()), &copies);
    EXPECT_EQ(&SelectQueue(other->CreateBuffer({4})->All()), &other->GetQueue());
}

TEST(Runtime, BorrowsOnTheCurrentDevice) {
    const Ref<Device> device = Device::Create({Backend::Cpu});
    const ScopedDevice scope(device);
    std::vector<uint32_t> memory(1);

    const Ref<Buffer> borrowed = Borrow({reinterpret_cast<std::byte*>(memory.data()), 4});
    Fill(borrowed->All(), 5).Wait();

    EXPECT_EQ(&borrowed->GetDevice(), device.Get());
    EXPECT_EQ(memory, std::vector<uint32_t>{5});
}

TEST(Runtime, FreeFunctionsWorkOnTheCurrentDevice) {
    const Ref<Device> device = Device::Create({Backend::Cpu});
    const ScopedDevice scope(device);
    const std::vector<uint32_t> values = {1, 2};

    const Ref<Buffer> source = CreateBuffer(values, "source");
    const Ref<Buffer> target = CreateBuffer(8);
    Copy(target->All(), source->All());
    EXPECT_EQ(Read<uint32_t>(target->All()), values);

    Fill(target->Slice(0, 4), 9);
    Write(target->Slice(4, 4), std::vector<uint32_t>{8});
    std::vector<uint32_t> host(2);
    const Operation read = ReadAsync(target->All(), {reinterpret_cast<std::byte*>(host.data()), 8});
    Flush();
    read.Wait();
    EXPECT_EQ(host, (std::vector<uint32_t>{9, 8}));

    const BufferRange staged = Upload(values);
    Follow(device->CreateQueue().Copy(target->All(), staged));
    Synchronize();
    EXPECT_EQ(ReadAsync(target->All()).Values<uint32_t>(), values);
}

} // namespace
} // namespace chrono_compute::device
