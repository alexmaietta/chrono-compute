// SPDX-License-Identifier: BSD-3-Clause
#include <cstdint>
#include <functional>
#include <string>

#include <gtest/gtest.h>

#include "chrono_compute/device/device.h"
#include "chrono_compute/util/error.h"

namespace chrono_compute::device {
namespace {

constexpr uint32_t kGroupThreads = 64;
constexpr uint32_t kParallelThreads = 1u << 17;
constexpr const char* kFailure = "submission 1 of a CPU queue failed: the kernel exploded";

void Explode(const GroupRange&, void*) {
    throw util::Error("the kernel exploded");
}

constexpr EmbeddedCode kExplodingCode[] = {
    {KernelTarget::Cpu, Determinism::None, "Explode", {}, {&Explode, nullptr}}};
constexpr KernelModule kExplodingModule{"exploding", "exploding", kExplodingCode};
constexpr EntryPoint<NoParams> kExplode(kExplodingModule, "Explode", {kGroupThreads, 1, 1});

Ref<Device> CreateDevice() {
    DeviceDesc desc;
    desc.backend = Backend::Cpu;
    return Device::Create(desc);
}

std::string CatchLoss(const std::function<void()>& run) {
    try {
        run();
    } catch (const util::DeviceLostError& error) {
        return error.what();
    }
    return "nothing was lost";
}

TEST(Failure, FailedLaunchLosesItsDeviceForGood) {
    const Ref<Device> device = CreateDevice();
    CommandQueue& queue = device->GetQueue();
    CommandQueue& other = device->CreateQueue();
    const Ref<Buffer> buffer = device->CreateBuffer({4});
    const Operation launched = queue.Launch(kExplode, Threads(kGroupThreads));

    EXPECT_EQ(CatchLoss([&] { launched.Wait(); }), kFailure);
    EXPECT_EQ(CatchLoss([&] { launched.Ready(); }), kFailure);
    EXPECT_EQ(CatchLoss([&] { queue.Fill(buffer->All(), 0); }), kFailure);
    EXPECT_EQ(CatchLoss([&] { other.Fill(buffer->All(), 0); }), kFailure);
    EXPECT_EQ(CatchLoss([&] {
                  other.Capture([&](CommandQueue& recorder) { recorder.Fill(buffer->All(), 0); });
              }),
              kFailure);
    EXPECT_EQ(CatchLoss([&] { other.WaitIdle(); }), kFailure);
}

TEST(Failure, FailuresOnPoolThreadsReachTheWaiter) {
    const Ref<Device> device = CreateDevice();

    const Operation launched = device->GetQueue().Launch(kExplode, Threads(kParallelThreads));

    EXPECT_EQ(CatchLoss([&] { launched.Wait(); }), kFailure);
}

TEST(Failure, QueuesFollowingAFailedQueueFailWithItsCause) {
    const Ref<Device> device = CreateDevice();
    CommandQueue& following = device->CreateQueue();
    const Ref<Buffer> buffer = device->CreateBuffer({4});
    const Operation launched = device->GetQueue().Launch(kExplode, Threads(kGroupThreads));

    EXPECT_EQ(CatchLoss([&] {
                  following.Follow(launched);
                  following.Fill(buffer->All(), 0);
                  following.WaitIdle();
              }),
              kFailure);
}

} // namespace
} // namespace chrono_compute::device
