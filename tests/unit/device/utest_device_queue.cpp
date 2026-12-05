// SPDX-License-Identifier: BSD-3-Clause
#include <cstddef>
#include <cstdint>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/device/device.h"
#include "chrono_compute/util/error.h"
#include "support/backends.h"

namespace chrono_compute::device {
namespace {

constexpr uint64_t kStagedBytes = 600 * 1024;
constexpr uint64_t kOversizedBytes = 2 << 20;

class Queue : public test::BackendTest {
  protected:
    Ref<Device> CreateDeviceWithout(Feature withheld) const {
        DeviceDesc desc;
        desc.withheld = {withheld};
        return CreateDevice(desc);
    }
};

CHRONO_COMPUTE_INSTANTIATE_BACKEND_TESTS(Queue);

void FinishASubmission(Device& device) {
    CommandQueue& queue = device.GetQueue();
    queue.Fill(device.CreateBuffer({4})->All(), 0);
    queue.WaitIdle();
}

TEST_P(Queue, WritesAndReadsBack) {
    const Ref<Device> device = GetDevice();
    CommandQueue& queue = device->GetQueue();
    const Ref<Buffer> buffer = device->CreateBuffer({12});
    const std::vector<uint32_t> written = {1, 2, 3};

    queue.Write(buffer->All(), written);
    EXPECT_EQ(queue.ReadAsync(buffer->All()).Values<uint32_t>(), written);
}

TEST_P(Queue, CopiesBetweenBuffers) {
    const Ref<Device> device = GetDevice();
    CommandQueue& queue = device->GetQueue();
    const Ref<Buffer> source = device->CreateBuffer({8});
    const Ref<Buffer> destination = device->CreateBuffer({8});
    const std::vector<uint32_t> written = {5, 6};

    queue.Write(source->All(), written);
    queue.Copy(destination->Slice(4, 4), source->Slice(0, 4));
    EXPECT_EQ(queue.ReadAsync(destination->All()).Values<uint32_t>(),
              (std::vector<uint32_t>{0, 5}));
}

TEST_P(Queue, FillsWithARepeatedWord) {
    const Ref<Device> device = GetDevice();
    CommandQueue& queue = device->GetQueue();
    const Ref<Buffer> buffer = device->CreateBuffer({12});

    queue.Fill(buffer->Slice(4, 8), 0xdeadbeefu);
    EXPECT_EQ(queue.ReadAsync(buffer->All()).Values<uint32_t>(),
              (std::vector<uint32_t>{0, 0xdeadbeefu, 0xdeadbeefu}));
    EXPECT_THROW(queue.Fill(buffer->Slice(2, 4), 0), util::Error);
}

TEST_P(Queue, RejectsCopiesThatOverlapOrOverflow) {
    const Ref<Device> device = GetDevice();
    CommandQueue& queue = device->GetQueue();
    const Ref<Buffer> buffer = device->CreateBuffer({16});

    EXPECT_THROW(queue.Copy(buffer->Slice(4, 8), buffer->Slice(0, 8)), util::Error);
    EXPECT_THROW(queue.Copy(buffer->Slice(0, 4), buffer->Slice(8, 8)), util::Error);
    EXPECT_NO_THROW(queue.Copy(buffer->Slice(8, 8), buffer->Slice(0, 8)));
}

TEST_P(Queue, RejectsBuffersOfAnotherDevice) {
    const Ref<Device> device = GetDevice();
    const Ref<Buffer> foreign = CreateDevice()->CreateBuffer({4});
    EXPECT_THROW(device->GetQueue().Fill(foreign->All(), 0), util::Error);
}

TEST_P(Queue, ReadsSeveralRangesIntoOneDownload) {
    const Ref<Device> device = GetDevice();
    CommandQueue& queue = device->GetQueue();
    const Ref<Buffer> buffer = device->CreateBuffer({12});
    queue.Write(buffer->All(), std::vector<uint32_t>{1, 2, 3});

    const BufferRange ranges[] = {buffer->Slice(8, 4), buffer->Slice(0, 4)};
    EXPECT_EQ(queue.ReadAsync(ranges).Values<uint32_t>(), (std::vector<uint32_t>{3, 1}));
}

TEST_P(Queue, DownloadsRejectPartialValues) {
    const Ref<Device> device = GetDevice();
    const Ref<Buffer> buffer = device->CreateBuffer({6});
    EXPECT_THROW(device->GetQueue().ReadAsync(buffer->All()).Values<uint32_t>(), util::Error);
}

TEST_P(Queue, ReadsDirectlyIntoCallerMemory) {
    const Ref<Device> device = GetDevice();
    CommandQueue& queue = device->GetQueue();
    const Ref<Buffer> buffer = device->CreateBuffer({8});
    queue.Write(buffer->All(), std::vector<uint32_t>{4, 8});

    std::vector<uint32_t> host(2);
    queue.ReadAsync(buffer->All(), {reinterpret_cast<std::byte*>(host.data()), 8}).Wait();
    EXPECT_EQ(host, (std::vector<uint32_t>{4, 8}));
}

TEST_P(Queue, StagesReadsWithoutHostMemoryAccessOrImport) {
    for (const Feature withheld : {Feature::HostMemoryAccess, Feature::HostMemoryImport}) {
        const Ref<Device> device = CreateDeviceWithout(withheld);
        CommandQueue& queue = device->GetQueue();
        const Ref<Buffer> buffer = device->CreateBuffer({8});
        queue.Write(buffer->All(), std::vector<uint32_t>{4, 8});

        std::vector<uint32_t> host(2);
        const Operation read =
            queue.ReadAsync(buffer->All(), {reinterpret_cast<std::byte*>(host.data()), 8});
        queue.Flush();
        while (!read.Ready()) {
            std::this_thread::yield();
        }
        EXPECT_EQ(host, (std::vector<uint32_t>{4, 8})) << FeatureName(withheld);
    }
}

TEST_P(Queue, RejectsReadsIntoMemoryOfAnotherSize) {
    const Ref<Device> device = GetDevice();
    const Ref<Buffer> buffer = device->CreateBuffer({8});
    std::vector<std::byte> host(4);
    EXPECT_THROW(device->GetQueue().ReadAsync(buffer->All(), host), util::Error);
}

TEST_P(Queue, KeepsHeldUploadsIntact) {
    const Ref<Device> device = GetDevice();
    CommandQueue& queue = device->GetQueue();
    const std::vector<std::byte> first(kStagedBytes, std::byte{1});
    const BufferRange held = queue.Upload(first);
    FinishASubmission(*device);

    queue.Upload(std::vector<std::byte>(kStagedBytes, std::byte{2}));
    EXPECT_EQ(std::vector<std::byte>(held.HostView().begin(), held.HostView().end()), first);
}

TEST_P(Queue, ReusesStagingMemoryOnceReleased) {
    const Ref<Device> device = CreateDevice();
    CommandQueue& queue = device->GetQueue();
    queue.Upload(std::vector<std::byte>(kStagedBytes));
    FinishASubmission(*device);
    const uint64_t allocations = device->MemoryUsage().allocations;

    queue.Upload(std::vector<std::byte>(kStagedBytes));
    EXPECT_EQ(device->MemoryUsage().allocations, allocations);
}

TEST_P(Queue, ReusesStagingMemoryNoCommandUsed) {
    const Ref<Device> device = CreateDevice();
    CommandQueue& queue = device->GetQueue();
    queue.Upload(std::vector<std::byte>(kStagedBytes));
    const uint64_t allocations = device->MemoryUsage().allocations;

    queue.Upload(std::vector<std::byte>(kStagedBytes));
    EXPECT_EQ(device->MemoryUsage().allocations, allocations);
}

TEST_P(Queue, KeepsUploadsUntilTheirCopyRuns) {
    const Ref<Device> device = GetDevice();
    CommandQueue& queue = device->GetQueue();
    const Ref<Buffer> destination = device->CreateBuffer({kStagedBytes});
    const std::vector<std::byte> first(kStagedBytes, std::byte{1});
    queue.Copy(destination->All(), queue.Upload(first));

    queue.Upload(std::vector<std::byte>(kStagedBytes, std::byte{2}));
    EXPECT_EQ(queue.ReadAsync(destination->All()).Values<std::byte>(), first);
}

TEST_P(Queue, FreesOversizedStagingOnceReleased) {
    const Ref<Device> device = CreateDevice();
    device->GetQueue().Upload(std::vector<std::byte>(kOversizedBytes));

    EXPECT_EQ(device->MemoryUsage().allocatedBytes, 0u);
}

TEST_P(Queue, FreesBuffersOnceTheirOwnQueueFinishes) {
    const Ref<Device> device = CreateDevice();
    CommandQueue& idle = device->GetQueue();
    CommandQueue& reader = device->CreateQueue();
    idle.Fill(device->CreateBuffer({4})->All(), 0);
    const uint64_t held = device->MemoryUsage().allocatedBytes;

    reader.Fill(device->CreateBuffer({kStagedBytes})->All(), 1);
    reader.WaitIdle();
    EXPECT_EQ(device->MemoryUsage().allocatedBytes, held);

    idle.WaitIdle();
    EXPECT_EQ(device->MemoryUsage().allocatedBytes, 0u);
}

TEST_P(Queue, ReusesReadbackStagingForRepeatedReads) {
    constexpr int kReads = 64;
    const Ref<Device> device = CreateDevice();
    CommandQueue& reader = device->CreateQueue();
    const Ref<Buffer> buffer = device->CreateBuffer({4});
    reader.ReadAsync(buffer->All()).Wait();
    const uint64_t allocations = device->MemoryUsage().allocations;

    for (int read = 0; read < kReads; ++read) {
        reader.ReadAsync(buffer->All()).Wait();
    }
    EXPECT_EQ(device->MemoryUsage().allocations, allocations);
}

TEST_P(Queue, TracksSubmissions) {
    const Ref<Device> device = GetDevice();
    CommandQueue& queue = device->CreateQueue();
    EXPECT_EQ(queue.Mark().Value(), 0u);
    EXPECT_TRUE(queue.Mark().Ready());

    const Operation fill = queue.Fill(device->CreateBuffer({4})->All(), 1);
    EXPECT_EQ(fill.Value(), 1u);
    EXPECT_EQ(queue.Submitted(), 0u);

    EXPECT_EQ(queue.Flush().Value(), 1u);
    EXPECT_EQ(queue.Flush().Value(), 1u);
    fill.Wait();
    EXPECT_TRUE(fill.Ready());
    EXPECT_EQ(queue.Completed(), 1u);
}

TEST_P(Queue, RefusesToWaitOnUnrecordedWork) {
    const Ref<Device> device = GetDevice();
    EXPECT_THROW(device->CreateQueue().Wait(5), util::Error);
}

TEST_P(Queue, FollowsWorkOnAnotherQueue) {
    const Ref<Device> device = GetDevice();
    CommandQueue& writer = device->CreateQueue();
    CommandQueue& reader = device->CreateQueue();
    const Ref<Buffer> buffer = device->CreateBuffer({4});

    const Operation written = writer.Fill(buffer->All(), 3);
    reader.Follow(written);
    EXPECT_EQ(writer.Submitted(), 1u);
    EXPECT_EQ(reader.ReadAsync(buffer->All()).Values<uint32_t>(), (std::vector<uint32_t>{3}));
}

TEST_P(Queue, FollowsOnlyItsOwnDevice) {
    const Ref<Device> device = GetDevice();
    const Ref<Device> other = CreateDevice();
    const Operation foreign = other->GetQueue().Fill(other->CreateBuffer({4})->All(), 0);
    EXPECT_THROW(device->GetQueue().Follow(foreign), util::UnsupportedError);
}

TEST_P(Queue, ServesSeveralThreadsAtOnce) {
    constexpr uint32_t kThreads = 4;
    constexpr uint32_t kRounds = 50;
    const Ref<Device> device = GetDevice();
    CommandQueue& queue = device->GetQueue();

    std::vector<std::vector<uint32_t>> seen(kThreads);
    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (uint32_t thread = 0; thread < kThreads; ++thread) {
        threads.emplace_back([&, thread] {
            const Ref<Buffer> buffer = device->CreateBuffer({4});
            for (uint32_t round = 0; round < kRounds; ++round) {
                queue.Fill(buffer->All(), thread * kRounds + round);
                seen[thread].push_back(queue.ReadAsync(buffer->All()).Values<uint32_t>()[0]);
            }
        });
    }
    for (std::thread& thread : threads) {
        thread.join();
    }

    for (uint32_t thread = 0; thread < kThreads; ++thread) {
        ASSERT_EQ(seen[thread].size(), kRounds);
        EXPECT_EQ(seen[thread].front(), thread * kRounds);
        EXPECT_EQ(seen[thread].back(), thread * kRounds + kRounds - 1);
    }
}

TEST_P(Queue, DrainsStagedReadsWaitedOnFromSeveralThreads) {
    constexpr uint32_t kThreads = 8;
    constexpr uint32_t kRounds = 50;
    const Ref<Device> device = CreateDeviceWithout(Feature::HostMemoryAccess);
    CommandQueue& queue = device->GetQueue();

    std::vector<std::vector<uint32_t>> seen(kThreads, std::vector<uint32_t>(kRounds));
    std::vector<std::thread> threads;
    threads.reserve(kThreads);
    for (uint32_t thread = 0; thread < kThreads; ++thread) {
        threads.emplace_back([&, thread] {
            const Ref<Buffer> buffer = device->CreateBuffer({4});
            for (uint32_t round = 0; round < kRounds; ++round) {
                queue.Fill(buffer->All(), thread * kRounds + round);
                const util::Span<std::byte> destination = {
                    reinterpret_cast<std::byte*>(&seen[thread][round]), sizeof(uint32_t)};
                queue.ReadAsync(buffer->All(), destination).Wait();
            }
        });
    }
    for (std::thread& thread : threads) {
        thread.join();
    }

    for (uint32_t thread = 0; thread < kThreads; ++thread) {
        for (uint32_t round = 0; round < kRounds; ++round) {
            ASSERT_EQ(seen[thread][round], thread * kRounds + round) << "thread " << thread;
        }
    }
}

TEST_P(Queue, InsertsBarriersOnlyBetweenConflictingAccesses) {
    const Ref<Device> device = CreateDevice();
    CommandQueue& queue = device->GetQueue();
    const Ref<Buffer> source = device->CreateBuffer({16});
    const Ref<Buffer> target = device->CreateBuffer({16});

    queue.Copy(target->Slice(0, 8), source->Slice(0, 8));
    queue.Copy(target->Slice(8, 8), source->Slice(0, 8));
    queue.Copy(source->Slice(8, 8), target->Slice(4, 8));
    queue.Fill(target->Slice(0, 4), 0);
    queue.Fill(target->Slice(0, 4), 1);
    queue.Flush();

    EXPECT_EQ(device->Traffic().barriers, 2u);

    queue.Flush();
    queue.Fill(target->Slice(0, 4), 2);
    EXPECT_EQ(device->Traffic().barriers, 2u);
}

TEST_P(Queue, CountsTraffic) {
    const Ref<Device> device = CreateDevice();
    CommandQueue& queue = device->GetQueue();
    const Ref<Buffer> buffer = device->CreateBuffer({8});

    queue.Write(buffer->All(), std::vector<std::byte>(8));
    queue.ReadAsync(buffer->Slice(0, 4)).Wait();

    const TrafficStats traffic = device->Traffic();
    EXPECT_EQ(traffic.uploadedBytes, 8u);
    EXPECT_EQ(traffic.copiedBytes, 8u);
    EXPECT_EQ(traffic.downloadedBytes, 4u);
}

} // namespace
} // namespace chrono_compute::device
