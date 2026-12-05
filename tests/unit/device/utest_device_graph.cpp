// SPDX-License-Identifier: BSD-3-Clause
#include <array>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/device/device.h"
#include "chrono_compute/device/runtime.h"
#include "chrono_compute/util/error.h"
#include "chrono_compute_device_tests/arithmetic.h"
#include "support/backends.h"

namespace chrono_compute::device {
namespace {

using ::test::kernels::AddScalar;
using ::test::kernels::AddTable;
using ::test::kernels::TableParams;

constexpr uint32_t kFloats = 4;
constexpr uint64_t kBytes = kFloats * sizeof(float);
constexpr uint32_t kDirt = 0xDEADBEEF;

using Graphs = test::BackendTest;

Ref<Graph> CaptureAdd(CommandQueue& queue, const BufferRange& values, float addend) {
    return queue.Capture([&](CommandQueue& recorder) {
        recorder.Launch(AddScalar, Threads(kFloats), {values, kFloats, addend});
    });
}

std::vector<float> ReadFloats(CommandQueue& queue, const BufferRange& values) {
    return queue.ReadAsync(values).Values<float>();
}

TEST_P(Graphs, ReplaysItsWorkOnEveryLaunch) {
    const Ref<Device> device = GetDevice();
    CommandQueue& queue = device->GetQueue();
    const Ref<Buffer> values = device->CreateBuffer({kBytes});

    const Ref<Graph> graph = CaptureAdd(queue, values->All(), 1.0f);
    EXPECT_EQ(ReadFloats(queue, values->All()), std::vector<float>(kFloats, 0.0f));

    queue.Launch(*graph);
    queue.Launch(*graph);
    EXPECT_EQ(ReadFloats(queue, values->All()), std::vector<float>(kFloats, 2.0f));
}

TEST_P(Graphs, RuntimeCapturesWorkOnTheCurrentQueue) {
    const Ref<Device> device = GetDevice();
    const ScopedDevice scope(device);
    const Ref<Buffer> values = device->CreateBuffer({kBytes});

    const Ref<Graph> graph =
        Capture([&] { Launch(AddScalar, Threads(kFloats), {values->All(), kFloats, 3.0f}); });
    EXPECT_EQ(Read<float>(values->All()), std::vector<float>(kFloats, 0.0f));

    Launch(*graph);
    EXPECT_EQ(Read<float>(values->All()), std::vector<float>(kFloats, 3.0f));
}

TEST_P(Graphs, UpdatesChangeTheParamsOfLaterLaunches) {
    const Ref<Device> device = GetDevice();
    CommandQueue& queue = device->GetQueue();
    const Ref<Buffer> values = device->CreateBuffer({kBytes});
    const Ref<Graph> graph = CaptureAdd(queue, values->All(), 1.0f);

    queue.Launch(*graph);
    graph->Update(AddScalar, {values->All(), kFloats, 10.0f});
    queue.Launch(*graph);

    EXPECT_EQ(ReadFloats(queue, values->All()), std::vector<float>(kFloats, 11.0f));
}

TEST_P(Graphs, UpdatesParamsPassedByAddressWithoutTouchingPendingLaunches) {
    const Ref<Device> device = GetDevice();
    CommandQueue& queue = device->GetQueue();
    const Ref<Buffer> values = device->CreateBuffer({kBytes});
    TableParams params{values->All(), 1};
    params.addends[0] = 1.0f;
    const Ref<Graph> graph = queue.Capture(
        [&](CommandQueue& recorder) { recorder.Launch(AddTable, Threads(1), params); });

    queue.Launch(*graph);
    params.addends[0] = 2.0f;
    graph->Update(AddTable, params);
    queue.Launch(*graph);
    const float pendingUpdate = ReadFloats(queue, values->All())[0];
    params.addends[0] = 4.0f;
    graph->Update(AddTable, params);
    queue.Launch(*graph);

    EXPECT_EQ(pendingUpdate, 3.0f);
    EXPECT_EQ(ReadFloats(queue, values->All())[0], 7.0f);
}

TEST_P(Graphs, RefusesUpdatesThatPointAtOtherBuffers) {
    const Ref<Device> device = GetDevice();
    const Ref<Buffer> values = device->CreateBuffer({kBytes});
    const Ref<Buffer> other = device->CreateBuffer({kBytes});
    const Ref<Graph> graph = CaptureAdd(device->GetQueue(), values->All(), 1.0f);

    EXPECT_THROW(graph->Update(AddScalar, {other->All(), kFloats, 1.0f}), util::Error);
    EXPECT_THROW(graph->Update(AddScalar, {values->All(), kFloats, 1.0f}, 1), util::Error);
}

TEST_P(Graphs, CopyQueuesLaunchOnlyGraphsCapturedOnCopyQueues) {
    const Ref<Device> device = GetDevice();
    CommandQueue& copies = device->GetQueue(QueueKind::Copy);
    const Ref<Buffer> values = device->CreateBuffer({kBytes});
    const Ref<Graph> added = CaptureAdd(device->GetQueue(), values->All(), 1.0f);
    const Ref<Graph> filled =
        copies.Capture([&](CommandQueue& recorder) { recorder.Fill(values->All(), kDirt); });

    EXPECT_THROW(copies.Launch(*added), util::UnsupportedError);
    copies.Launch(*filled);

    EXPECT_EQ(copies.ReadAsync(values->All()).Values<uint32_t>(),
              std::vector<uint32_t>(kFloats, kDirt));
}

TEST_P(Graphs, RefusesWorkThatMustRunWhileCapturing) {
    const Ref<Device> device = GetDevice();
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

TEST_P(Graphs, CapturedOperationsCannotBeAwaited) {
    const Ref<Device> device = GetDevice();
    CommandQueue& queue = device->GetQueue();
    const Ref<Buffer> values = device->CreateBuffer({kBytes});
    std::vector<Operation> captured;

    queue.Capture([&](CommandQueue& recorder) {
        captured.push_back(
            recorder.Launch(AddScalar, Threads(kFloats), {values->All(), kFloats, 1.0f}));
    });

    ASSERT_EQ(captured.size(), 1u);
    EXPECT_THROW(captured.front().Wait(), util::UnsupportedError);
    EXPECT_THROW(static_cast<void>(captured.front().Ready()), util::UnsupportedError);
    EXPECT_THROW(queue.Follow(captured.front()), util::UnsupportedError);
}

TEST_P(Graphs, ClearsBuffersCreatedWhileCapturingBeforeTheyRun) {
    DeviceDesc desc;
    desc.withheld = {Feature::HostMemoryAccess};
    const Ref<Device> device = CreateDevice(desc);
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

TEST_P(Graphs, OrdersWorkFlushedApartInItsCapture) {
    const Ref<Device> device = GetDevice();
    CommandQueue& queue = device->GetQueue();
    const Ref<Buffer> source = device->CreateBuffer({kBytes});
    const Ref<Buffer> destination = device->CreateBuffer({kBytes});
    const Ref<Graph> graph = queue.Capture([&](CommandQueue& recorder) {
        recorder.Fill(source->All(), kDirt);
        recorder.Flush();
        recorder.Copy(destination->All(), source->All());
    });
    queue.WaitIdle();
    const uint64_t before = device->Traffic().barriers;

    queue.Launch(*graph);
    queue.WaitIdle();
    const uint64_t barriers = device->Traffic().barriers - before;

    EXPECT_EQ(barriers, 1u);
    EXPECT_EQ(queue.ReadAsync(destination->All()).Values<uint32_t>(),
              std::vector<uint32_t>(kFloats, kDirt));
}

TEST_P(Graphs, CountsItsCopiesOnEveryLaunch) {
    const Ref<Device> device = GetDevice();
    CommandQueue& queue = device->GetQueue();
    const Ref<Buffer> source = device->CreateBuffer({kBytes});
    const Ref<Buffer> destination = device->CreateBuffer({kBytes});
    queue.WaitIdle();
    const uint64_t before = device->Traffic().copiedBytes;

    const Ref<Graph> graph = queue.Capture(
        [&](CommandQueue& recorder) { recorder.Copy(destination->All(), source->All()); });
    EXPECT_EQ(device->Traffic().copiedBytes, before);

    queue.Launch(*graph);
    queue.Launch(*graph);
    queue.WaitIdle();
    EXPECT_EQ(device->Traffic().copiedBytes, before + 2 * kBytes);
}

TEST_P(Graphs, CountsItsBarriersOnEveryLaunch) {
    const Ref<Device> device = GetDevice();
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

CHRONO_COMPUTE_INSTANTIATE_BACKEND_TESTS(Graphs);

} // namespace
} // namespace chrono_compute::device
