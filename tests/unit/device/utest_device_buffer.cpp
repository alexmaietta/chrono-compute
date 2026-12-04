// SPDX-License-Identifier: BSD-3-Clause
#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/device/device.h"
#include "chrono_compute/util/error.h"

namespace chrono_compute::device {
namespace {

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
