// SPDX-License-Identifier: BSD-3-Clause
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/device/device.h"
#include "chrono_compute/device/runtime.h"
#include "chrono_compute/util/error.h"
#include "chrono_compute_device_tests/arithmetic.h"

namespace chrono_compute::device {
namespace {

using test::kernels::AddScalar;

constexpr uint32_t kFloats = 4;
constexpr uint64_t kBytes = kFloats * sizeof(float);
constexpr uint32_t kDirt = 0xDEADBEEF;

Ref<Device> CreateDeviceWithout(const Features& withheld = {}) {
    DeviceDesc desc;
    desc.backend = Backend::Cpu;
    desc.withheld = withheld;
    return Device::Create(desc);
}

Ref<Graph> CaptureAdd(CommandQueue& queue, const BufferRange& values, float addend) {
    return queue.Capture([&](CommandQueue& recorder) {
        recorder.Launch(AddScalar, Threads(kFloats), {values, kFloats, addend});
    });
}

std::vector<float> ReadFloats(CommandQueue& queue, const BufferRange& values) {
    return queue.ReadAsync(values).Values<float>();
}

TEST(Graph, ReplaysItsWorkOnEveryLaunch) {
    const Ref<Device> device = CreateDeviceWithout();
    CommandQueue& queue = device->GetQueue();
    const Ref<Buffer> values = device->CreateBuffer({kBytes});

    const Ref<Graph> graph = CaptureAdd(queue, values->All(), 1.0f);
    EXPECT_EQ(ReadFloats(queue, values->All()), std::vector<float>(kFloats, 0.0f));

    queue.Launch(*graph);
    queue.Launch(*graph);
    EXPECT_EQ(ReadFloats(queue, values->All()), std::vector<float>(kFloats, 2.0f));
}

TEST(Graph, RuntimeCapturesWorkOnTheCurrentQueue) {
    const Ref<Device> device = CreateDeviceWithout();
    const ScopedDevice scope(device);
    const Ref<Buffer> values = device->CreateBuffer({kBytes});

    const Ref<Graph> graph =
        Capture([&] { Launch(AddScalar, Threads(kFloats), {values->All(), kFloats, 3.0f}); });
    EXPECT_EQ(Read<float>(values->All()), std::vector<float>(kFloats, 0.0f));

    Launch(*graph);
    EXPECT_EQ(Read<float>(values->All()), std::vector<float>(kFloats, 3.0f));
}

TEST(Graph, UpdatesChangeTheParamsOfLaterLaunches) {
    const Ref<Device> device = CreateDeviceWithout();
    CommandQueue& queue = device->GetQueue();
    const Ref<Buffer> values = device->CreateBuffer({kBytes});
    const Ref<Graph> graph = CaptureAdd(queue, values->All(), 1.0f);

    queue.Launch(*graph);
    graph->Update(AddScalar, {values->All(), kFloats, 10.0f});
    queue.Launch(*graph);

    EXPECT_EQ(ReadFloats(queue, values->All()), std::vector<float>(kFloats, 11.0f));
}

TEST(Graph, RefusesUpdatesThatPointAtOtherBuffers) {
    const Ref<Device> device = CreateDeviceWithout();
    const Ref<Buffer> values = device->CreateBuffer({kBytes});
    const Ref<Buffer> other = device->CreateBuffer({kBytes});
    const Ref<Graph> graph = CaptureAdd(device->GetQueue(), values->All(), 1.0f);

    EXPECT_THROW(graph->Update(AddScalar, {other->All(), kFloats, 1.0f}), util::Error);
    EXPECT_THROW(graph->Update(AddScalar, {values->All(), kFloats, 1.0f}, 1), util::Error);
}

TEST(Graph, RefusesWorkThatMustRunWhileCapturing) {
    const Ref<Device> device = CreateDeviceWithout();
    CommandQueue& queue = device->GetQueue();
    const Ref<Buffer> values = device->CreateBuffer({kBytes});
    const Ref<Graph> inner = CaptureAdd(queue, values->All(), 1.0f);
    std::array<std::byte, kBytes> host{};

    queue.Capture([&](CommandQueue& recorder) {
        EXPECT_THROW(recorder.ReadAsync(values->All()), util::UnsupportedError);
        EXPECT_THROW(recorder.ReadAsync(values->All(), host), util::UnsupportedError);
        EXPECT_THROW(recorder.Follow(queue.Mark()), util::UnsupportedError);
        EXPECT_THROW(recorder.Launch(*inner), util::UnsupportedError);
        EXPECT_THROW(recorder.Completed(), util::UnsupportedError);
        EXPECT_THROW(recorder.WaitIdle(), util::UnsupportedError);
    });
}

TEST(Graph, CapturedOperationsCannotBeAwaited) {
    const Ref<Device> device = CreateDeviceWithout();
    CommandQueue& queue = device->GetQueue();
    const Ref<Buffer> values = device->CreateBuffer({kBytes});
    std::optional<Operation> captured;

    queue.Capture([&](CommandQueue& recorder) {
        captured = recorder.Launch(AddScalar, Threads(kFloats), {values->All(), kFloats, 1.0f});
    });

    EXPECT_THROW(captured->Wait(), util::UnsupportedError);
    EXPECT_THROW(static_cast<void>(captured->Ready()), util::UnsupportedError);
    EXPECT_THROW(queue.Follow(*captured), util::UnsupportedError);
}

TEST(Graph, ClearsBuffersCreatedWhileCapturingBeforeTheyRun) {
    const Ref<Device> device = CreateDeviceWithout({Feature::HostMemoryAccess});
    CommandQueue& queue = device->GetQueue();
    const Ref<Buffer> result = device->CreateBuffer({kBytes});
    queue.Fill(device->CreateBuffer({kBytes})->All(), kDirt);
    queue.WaitIdle();

    const Ref<Graph> graph = queue.Capture([&](CommandQueue& recorder) {
        const Ref<Buffer> created = device->CreateBuffer({kBytes});
        recorder.Launch(AddScalar, Threads(kFloats), {created->All(), kFloats, 1.0f});
        recorder.Copy(result->All(), created->All());
    });
    queue.Launch(*graph);

    EXPECT_EQ(ReadFloats(queue, result->All()), std::vector<float>(kFloats, 1.0f));
}

TEST(Graph, CountsItsBarriersOnEveryLaunch) {
    const Ref<Device> device = CreateDeviceWithout();
    CommandQueue& queue = device->GetQueue();
    const Ref<Buffer> values = device->CreateBuffer({kBytes});
    queue.WaitIdle();
    const uint64_t before = device->Traffic().barriers;

    const Ref<Graph> graph = queue.Capture([&](CommandQueue& recorder) {
        recorder.Launch(AddScalar, Threads(kFloats), {values->All(), kFloats, 1.0f});
        recorder.Launch(AddScalar, Threads(kFloats), {values->All(), kFloats, 1.0f});
    });
    EXPECT_EQ(device->Traffic().barriers, before);

    queue.Launch(*graph);
    queue.Launch(*graph);
    queue.WaitIdle();
    EXPECT_EQ(device->Traffic().barriers, before + 3);
}

} // namespace
} // namespace chrono_compute::device
