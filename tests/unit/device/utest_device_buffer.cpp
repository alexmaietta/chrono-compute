// SPDX-License-Identifier: BSD-3-Clause
#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/device/device.h"
#include "chrono_compute/util/error.h"

namespace chrono_compute::device {
namespace {

constexpr uint32_t kDirt = 0xDEADBEEF;

Ref<Device> CreateDeviceWithout(const Features& withheld) {
    DeviceDesc desc;
    desc.backend = Backend::Cpu;
    desc.withheld = withheld;
    return Device::Create(desc);
}

TEST(Buffer, MayBeEmpty) {
    const Ref<Device> device = Device::Create({Backend::Cpu});
    const Ref<Buffer> empty = device->CreateBuffer({0, MemoryType::Device, "empty"});

    EXPECT_EQ(empty->Bytes(), 0u);
    EXPECT_EQ(empty->Label(), "empty");
    const Download download = device->GetQueue().ReadAsync(empty->All());
    EXPECT_TRUE(download.Bytes().empty());
}

TEST(Buffer, StartsZeroedAtEverySize) {
    const Ref<Device> device = Device::Create({Backend::Cpu});
    constexpr uint64_t kSizes[] = {12, (uint64_t(1) << 18) + 12};

    for (const uint64_t bytes : kSizes) {
        const Ref<Buffer> buffer = device->CreateBuffer({bytes});
        const std::vector<std::byte> read =
            device->GetQueue().ReadAsync(buffer->All()).Values<std::byte>();
        EXPECT_EQ(read, std::vector<std::byte>(bytes)) << bytes << " bytes";
    }
}

TEST(Buffer, StartsZeroedOnRecycledMemory) {
    constexpr uint64_t kBytes = 12;
    for (const Features& withheld : {Features{}, Features{Feature::HostMemoryAccess}}) {
        const Ref<Device> device = CreateDeviceWithout(withheld);
        CommandQueue& queue = device->GetQueue();
        for (const MemoryType memory : {MemoryType::Device, MemoryType::Upload}) {
            queue.Fill(device->CreateBuffer({kBytes, memory})->All(), kDirt);
            queue.WaitIdle();

            const Ref<Buffer> recycled = device->CreateBuffer({kBytes, memory});
            EXPECT_EQ(queue.ReadAsync(recycled->All()).Values<std::byte>(),
                      std::vector<std::byte>(kBytes))
                << "memory type " << int(memory) << ", withholding host memory access "
                << withheld.Has(Feature::HostMemoryAccess);
        }
    }
}

TEST(Buffer, FreesBuffersDroppedBeforeTheirClear) {
    const Ref<Device> device = CreateDeviceWithout({Feature::HostMemoryAccess});
    device->CreateBuffer({1000});

    EXPECT_EQ(device->MemoryUsage().allocatedBytes, 0u);
}

TEST(Buffer, FreesClearedBuffersOnceTheirQueueFinishes) {
    const Ref<Device> device = CreateDeviceWithout({Feature::HostMemoryAccess});
    CommandQueue& queue = device->GetQueue();
    queue.Fill(device->CreateBuffer({1000})->All(), kDirt);

    queue.WaitIdle();
    EXPECT_EQ(device->MemoryUsage().allocatedBytes, 0u);
}

TEST(Buffer, PoolsSmallBuffersInSharedMemory) {
    const Ref<Device> device = Device::Create({Backend::Cpu});
    const Ref<Buffer> first = device->CreateBuffer({1000});
    const uint64_t reserved = device->MemoryUsage().reservedBytes;

    const Ref<Buffer> second = device->CreateBuffer({1000});
    EXPECT_EQ(device->MemoryUsage().reservedBytes, reserved);
    EXPECT_GE(second->Address(), first->Address() + first->Bytes());
}

TEST(Buffer, JoinsTheMemoryOfDroppedNeighbours) {
    const Ref<Device> device = Device::Create({Backend::Cpu});
    Ref<Buffer> first = device->CreateBuffer({1000});
    Ref<Buffer> second = device->CreateBuffer({3000});
    const uint64_t address = first->Address();

    first.Reset();
    second.Reset();
    EXPECT_EQ(device->CreateBuffer({4000})->Address(), address);
}

TEST(Buffer, GivesLargeBuffersTheirOwnMemory) {
    constexpr uint64_t kLargeBytes = uint64_t(2) << 20;
    const Ref<Device> device = Device::Create({Backend::Cpu});
    const uint64_t reserved = device->MemoryUsage().reservedBytes;

    const Ref<Buffer> large = device->CreateBuffer({kLargeBytes});
    EXPECT_EQ(device->MemoryUsage().reservedBytes, reserved + kLargeBytes);
}

TEST(Buffer, RecyclesSmallBuffersCreatedEveryFrame) {
    constexpr int kFrames = 100;
    constexpr int kBuffersPerFrame = 64;
    constexpr uint64_t kLargestBytes = 32 * 1024;
    const Ref<Device> device = Device::Create({Backend::Cpu});
    std::mt19937 rng(7);
    std::uniform_int_distribution<uint64_t> sizes(1, kLargestBytes);
    std::vector<Ref<Buffer>> kept;
    uint64_t reserved = 0;

    for (int frame = 0; frame < kFrames; ++frame) {
        std::vector<Ref<Buffer>> live = kept;
        for (int index = 0; index < kBuffersPerFrame; ++index) {
            live.push_back(device->CreateBuffer({sizes(rng)}));
        }

        std::sort(live.begin(), live.end(), [](const Ref<Buffer>& left, const Ref<Buffer>& right) {
            return left->Address() < right->Address();
        });
        for (size_t index = 1; index < live.size(); ++index) {
            ASSERT_LE(live[index - 1]->Address() + live[index - 1]->Bytes(), live[index]->Address())
                << "frame " << frame;
        }

        std::shuffle(live.begin(), live.end(), rng);
        kept.assign(live.begin(), live.begin() + kBuffersPerFrame / 2);
        reserved = frame == 0 ? device->MemoryUsage().reservedBytes : reserved;
    }
    EXPECT_EQ(device->MemoryUsage().reservedBytes, reserved);
}

TEST(Buffer, ShowsOnlyHostVisibleMemoryToTheHost) {
    const Ref<Device> device = Device::Create({Backend::Cpu});
    const Ref<Buffer> upload = device->CreateBuffer({16, MemoryType::Upload});
    EXPECT_EQ(upload->HostView().size(), 16u);
    EXPECT_EQ(upload->Slice(4, 8).HostView().data(), upload->HostView().data() + 4);

    const Ref<Buffer> local = device->CreateBuffer({16, MemoryType::Device});
    EXPECT_THROW(local->HostView(), util::Error);
}

TEST(Buffer, RangesStayInsideTheirBuffer) {
    const Ref<Device> device = Device::Create({Backend::Cpu});
    const Ref<Buffer> buffer = device->CreateBuffer({16});

    const BufferRange back = buffer->Slice(8, 8);
    EXPECT_EQ(back.Slice(4, 4).Offset(), 12u);
    EXPECT_EQ(&back.GetBuffer(), buffer.Get());
    EXPECT_THROW(buffer->Slice(8, 9), util::Error);
    EXPECT_THROW(back.Slice(4, 5), util::Error);
    EXPECT_THROW(BufferRange(nullptr, 0, 0), util::Error);
}

TEST(Buffer, RangesJoinOnlyWhenAdjacent) {
    const Ref<Device> device = Device::Create({Backend::Cpu});
    const Ref<Buffer> buffer = device->CreateBuffer({12});
    const BufferRange front = buffer->Slice(0, 4);
    const BufferRange middle = buffer->Slice(4, 4);

    EXPECT_TRUE(front.Precedes(middle));
    EXPECT_FALSE(middle.Precedes(front));
    EXPECT_FALSE(front.Precedes(buffer->Slice(8, 4)));
    EXPECT_FALSE(front.Precedes(device->CreateBuffer({12})->Slice(4, 4)));

    const BufferRange joined = front.Join(middle);
    EXPECT_EQ(joined.Offset(), 0u);
    EXPECT_EQ(joined.Bytes(), 8u);
    EXPECT_THROW(middle.Join(front), util::Error);
}

TEST(Buffer, BorrowedMemoryIsTheCallersMemory) {
    const Ref<Device> device = Device::Create({Backend::Cpu});
    std::vector<uint32_t> host(4);
    const auto keep = std::make_shared<int>(0);
    Ref<Buffer> borrowed = device->Borrow(
        {reinterpret_cast<std::byte*>(host.data()), host.size() * sizeof(uint32_t)}, keep);
    EXPECT_EQ(keep.use_count(), 2);

    device->GetQueue().Fill(borrowed->All(), 9);
    device->Synchronize();
    EXPECT_EQ(host, (std::vector<uint32_t>{9, 9, 9, 9}));

    borrowed.Reset();
    EXPECT_EQ(keep.use_count(), 1);
}

TEST(Buffer, BorrowingNeedsHostMemoryImport) {
    DeviceDesc desc;
    desc.backend = Backend::Cpu;
    desc.withheld = {Feature::HostMemoryImport};
    std::vector<std::byte> host(4);
    EXPECT_THROW(Device::Create(desc)->Borrow(host), util::UnsupportedError);
}

} // namespace
} // namespace chrono_compute::device
