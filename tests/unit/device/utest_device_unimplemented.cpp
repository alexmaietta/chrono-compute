// SPDX-License-Identifier: BSD-3-Clause
#include <cstddef>
#include <functional>
#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/device/device.h"
#include "chrono_compute/device/native/cuda.h"
#include "chrono_compute/device/native/hip.h"
#include "chrono_compute/device/native/metal.h"
#include "chrono_compute/device/native/vulkan.h"
#include "chrono_compute/util/error.h"
#include "chrono_compute_device_tests/arithmetic.h"

namespace chrono_compute::device {
namespace {

using ::test::kernels::AddScalar;

constexpr uint64_t kBytes = 16;

std::string CatchUnsupported(const std::function<void()>& run) {
    try {
        run();
    } catch (const util::UnsupportedError& error) {
        return error.what();
    }
    return "nothing was unsupported";
}

Ref<Device> CreateCpuDevice() {
    return Device::Create({Backend::Cpu});
}

TEST(Unimplemented, DeviceAdoption) {
    DeviceDesc desc;
    desc.adoption = std::make_shared<vulkan::Adoption>();

    EXPECT_EQ(CatchUnsupported([&] { Device::Create(desc); }),
              "device adoption isn't implemented yet");
}

TEST(Unimplemented, ExportableBuffers) {
    const Ref<Device> device = CreateCpuDevice();
    const Ref<Buffer> buffer = device->CreateBuffer({kBytes});

    EXPECT_EQ(
        CatchUnsupported([&] { device->CreateBuffer({kBytes, MemoryType::Device, "", true}); }),
        "exportable buffers isn't implemented yet");
    EXPECT_EQ(CatchUnsupported([&] { buffer->Export(); }), "Buffer::Export isn't implemented yet");
    EXPECT_EQ(CatchUnsupported([&] { device->ImportBuffer({}); }),
              "Device::ImportBuffer isn't implemented yet");
}

TEST(Unimplemented, TexturesAndSamplers) {
    const Ref<Device> device = CreateCpuDevice();

    EXPECT_EQ(CatchUnsupported([&] { device->CreateTexture({}); }),
              "Device::CreateTexture isn't implemented yet");
    EXPECT_EQ(CatchUnsupported([&] { device->ImportTexture({}, {}); }),
              "Device::ImportTexture isn't implemented yet");
    EXPECT_EQ(CatchUnsupported([&] { device->CreateSampler({}); }),
              "Device::CreateSampler isn't implemented yet");
}

TEST(Unimplemented, Timelines) {
    const Ref<Device> device = CreateCpuDevice();

    EXPECT_EQ(CatchUnsupported([&] { device->CreateTimeline(); }),
              "Device::CreateTimeline isn't implemented yet");
    EXPECT_EQ(CatchUnsupported([&] { device->ImportTimeline({}); }),
              "Device::ImportTimeline isn't implemented yet");
}

TEST(Unimplemented, QueueOptionsAndStreams) {
    const Ref<Device> device = CreateCpuDevice();
    CommandQueue& queue = device->GetQueue();
    const Operation marked = queue.Mark();

    EXPECT_EQ(device->CreateQueue({QueueKind::Copy}).Kind(), QueueKind::Copy);
    EXPECT_EQ(
        CatchUnsupported([&] { device->CreateQueue({QueueKind::Compute, QueuePriority::High}); }),
        "queue priorities isn't implemented yet");
    EXPECT_EQ(CatchUnsupported(
                  [&] { device->CreateQueue({QueueKind::Compute, QueuePriority::Normal, true}); }),
              "queue timing isn't implemented yet");
    EXPECT_EQ(CatchUnsupported([&] { device->AdoptStream(0); }),
              "Device::AdoptStream isn't implemented yet");
    EXPECT_EQ(CatchUnsupported([&] { queue.NativeStream(); }),
              "CommandQueue::NativeStream isn't implemented yet");
    EXPECT_EQ(CatchUnsupported([&] { queue.FollowStream(0); }),
              "CommandQueue::FollowStream isn't implemented yet");
    EXPECT_EQ(CatchUnsupported([&] { queue.MakeStreamWait(marked, 0); }),
              "CommandQueue::MakeStreamWait isn't implemented yet");
    EXPECT_EQ(CatchUnsupported([&] { queue.GpuTime(marked); }),
              "CommandQueue::GpuTime isn't implemented yet");
    EXPECT_EQ(CatchUnsupported([&] { device->MemoryBudget(); }),
              "Device::MemoryBudget isn't implemented yet");
}

TEST(Unimplemented, DeclaredAccessesAndExtensionCommands) {
    const Ref<Device> device = CreateCpuDevice();
    CommandQueue& queue = device->GetQueue();
    const Ref<Buffer> values = device->CreateBuffer({kBytes});
    const std::vector<Access> accesses = {{values->All(), AccessMode::Write}};

    EXPECT_EQ(CatchUnsupported(
                  [&] { queue.Launch(AddScalar, Threads(1), {values->All(), 1, 1.0f}, accesses); }),
              "CommandQueue::Launch with declared accesses isn't implemented yet");
    EXPECT_EQ(CatchUnsupported([&] { queue.Record({nullptr, accesses, Stages::Compute}); }),
              "CommandQueue::Record isn't implemented yet");
}

TEST(Unimplemented, NativeHandles) {
    const Ref<Device> device = CreateCpuDevice();
    const Ref<Buffer> buffer = device->CreateBuffer({kBytes});

    EXPECT_EQ(CatchUnsupported([&] { vulkan::GetHandles(*device); }),
              "vulkan::GetHandles isn't implemented yet");
    EXPECT_EQ(CatchUnsupported([&] { vulkan::GetBufferHandle(buffer->All()); }),
              "vulkan::GetBufferHandle isn't implemented yet");
    EXPECT_EQ(CatchUnsupported([&] { vulkan::DescribeBindings(*device); }),
              "vulkan::DescribeBindings isn't implemented yet");
    EXPECT_EQ(CatchUnsupported([&] { vulkan::RunExclusive(device->GetQueue(), [](uint64_t) {}); }),
              "vulkan::RunExclusive isn't implemented yet");
    EXPECT_EQ(CatchUnsupported([&] { vulkan::ImportImage(*device, 0, {}, {}); }),
              "vulkan::ImportImage isn't implemented yet");
    EXPECT_EQ(CatchUnsupported([&] { vulkan::Present(device->GetQueue(), 0); }),
              "vulkan::Present isn't implemented yet");
    EXPECT_EQ(CatchUnsupported([&] { cuda::GetContext(*device); }),
              "cuda::GetContext isn't implemented yet");
    EXPECT_EQ(CatchUnsupported([&] { hip::GetContext(*device); }),
              "hip::GetContext isn't implemented yet");
    EXPECT_EQ(CatchUnsupported([&] { metal::GetHandles(*device); }),
              "metal::GetHandles isn't implemented yet");
}

} // namespace
} // namespace chrono_compute::device
