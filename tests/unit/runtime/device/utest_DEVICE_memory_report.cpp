// SPDX-License-Identifier: BSD-3-Clause

#include <cstddef>
#include <optional>
#include <string>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Buffer.h"
#include "chrono_compute/runtime/device/MemoryReport.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/spatial/bvh/Bvh.h"
#include "support/DeviceTest.h"

using namespace chrono_compute;

namespace {

constexpr size_t size = 4096;

class DEVICE_memory_report : public DeviceTest {
  protected:
    static MemoryUse FindUse(const std::string& label)
    {
        for (const MemoryUse& use : GetDevice().GetMemoryReport().uses)
        {
            if (use.label == label)
                return use;
        }
        return {};
    }
};

}  // namespace

TEST_F(DEVICE_memory_report, counts_memory_under_its_label_until_the_device_lets_go)
{
    const size_t used_before = GetDevice().GetMemoryReport().used_memory;
    std::optional<Buffer> buffer;
    {
        const ScopedMemoryLabel label("counted");
        buffer.emplace(GetDevice(), size);
    }

    EXPECT_EQ(FindUse("counted").size, size);
    EXPECT_EQ(FindUse("counted").allocation_count, 1u);
    EXPECT_EQ(GetDevice().GetMemoryReport().used_memory, used_before + size);

    buffer.reset();
    EXPECT_EQ(FindUse("counted").size, size);
    GetDevice().Synchronize();
    EXPECT_EQ(FindUse("counted").size, 0u);
    EXPECT_EQ(FindUse("counted").peak_size, size);
}

TEST_F(DEVICE_memory_report, joins_nested_labels_and_restores_the_outer_one)
{
    const ScopedMemoryLabel outer("terrain");
    const Array<Vec3> bounds = Zeros<Vec3>({4}, GetStream());
    const Bvh bvh(bounds, bounds, GetStream());
    const Buffer after(GetDevice(), size);

    EXPECT_GT(FindUse("terrain/bvh").size, 0u);
    EXPECT_EQ(FindUse("terrain/bvh/bvh").size, 0u);
    EXPECT_EQ(FindUse("terrain").size, size + 4 * sizeof(Vec3));
}

TEST_F(DEVICE_memory_report, lists_the_largest_use_first_as_text)
{
    MemoryReport report = GetDevice().GetMemoryReport();
    report.uses = {{"terrain", 3 << 20, 4 << 20, 2}};

    EXPECT_THAT(
        report.ToString(), ::testing::HasSubstr("terrain       3.0 MiB in 2, peak 4.0 MiB")
    );
}

TEST_F(DEVICE_memory_report, refuses_memory_over_the_budget_and_says_what_holds_it)
{
    GetDevice().Synchronize();
    const size_t used = GetDevice().GetMemoryReport().used_memory;
    DeviceConfig config = GetDevice().GetConfig();
    config.memory_budget = used + size;
    const ScopedDeviceConfig scope(GetDevice(), config);
    const ScopedMemoryLabel label("budgeted");
    const Buffer held(GetDevice(), size);

    try
    {
        const Buffer refused(GetDevice(), size);
        FAIL() << "The buffer went over the budget";
    }
    catch (const OutOfMemoryError& error)
    {
        EXPECT_THAT(error.what(), ::testing::HasSubstr("over the memory budget"));
        EXPECT_THAT(error.what(), ::testing::HasSubstr("budgeted"));
    }
    EXPECT_EQ(GetDevice().GetMemoryReport().used_memory, used + size);
}

TEST_F(DEVICE_memory_report, reclaims_released_memory_before_the_budget_refuses)
{
    GetDevice().Synchronize();
    DeviceConfig config = GetDevice().GetConfig();
    config.memory_budget = GetDevice().GetMemoryReport().used_memory + size;
    const ScopedDeviceConfig scope(GetDevice(), config);

    std::optional<Buffer> buffer(std::in_place, GetDevice(), size);
    buffer.reset();

    EXPECT_NO_THROW(buffer.emplace(GetDevice(), size));
}

TEST_F(DEVICE_memory_report, measures_the_gaps_left_in_reserved_memory)
{
    GetDevice().Synchronize();
    std::vector<Buffer> buffers;
    for (int index = 0; index < 3; ++index)
        buffers.emplace_back(GetDevice(), 16 * size);

    const MemoryReport full = GetDevice().GetMemoryReport();
    if (!full.pools)
        GTEST_SKIP() << "This backend allocates every buffer on its own";
    EXPECT_GE(full.pools->allocated_size, 3 * 16 * size);
    EXPECT_GE(full.pools->reserved_size, full.pools->allocated_size);

    buffers.erase(buffers.begin() + 1);
    GetDevice().Synchronize();
    const MemoryPools pools = *GetDevice().GetMemoryReport().pools;
    EXPECT_LE(pools.allocated_size + 16 * size, full.pools->allocated_size);
    EXPECT_GE(pools.gap_count, 1u);
    EXPECT_GE(pools.largest_gap, 16 * size);
    EXPECT_LE(pools.largest_gap, pools.reserved_size - pools.allocated_size);
}

TEST_F(DEVICE_memory_report, counts_the_transfer_memory_of_a_stream_apart_from_the_budget)
{
    const auto find_uploads = [] {
        size_t uploads = 0;
        for (const MemoryUse& use : GetDevice().GetMemoryReport().internal_uses)
            uploads += use.label == "uploads" ? use.size : 0;
        return uploads;
    };
    const MemoryReport before = GetDevice().GetMemoryReport();
    const size_t uploads_before = find_uploads();
    {
        const Stream stream(GetDevice());
        const MemoryReport during = GetDevice().GetMemoryReport();
        EXPECT_GT(find_uploads(), uploads_before);
        EXPECT_GT(during.internal_memory, before.internal_memory);
        EXPECT_EQ(during.used_memory, before.used_memory);
    }
    EXPECT_EQ(GetDevice().GetMemoryReport().internal_memory, before.internal_memory);
}

TEST_F(DEVICE_memory_report, adds_up_what_the_driver_holds_without_our_buffers)
{
    const MemoryReport before = GetDevice().GetMemoryReport();
    if (!before.driver_memory)
        GTEST_SKIP() << "This driver does not report its own memory";

    size_t total = 0;
    for (const MemoryUse& use : before.driver_uses)
        total += use.size;
    EXPECT_GT(total, 0u);
    EXPECT_EQ(*before.driver_memory, total);

    constexpr size_t large_size = 256 << 20;
    const Buffer buffer(GetDevice(), large_size);
    EXPECT_LT(*GetDevice().GetMemoryReport().driver_memory, *before.driver_memory + large_size);
}

TEST_F(DEVICE_memory_report, prints_pools_and_internal_memory)
{
    MemoryReport report;
    report.pools = MemoryPools{64 << 20, 48 << 20, 3, 8 << 20};
    report.internal_memory = 32 << 20;
    report.internal_uses = {{"uploads", 32 << 20, 32 << 20, 1}};

    EXPECT_THAT(
        report.ToString(),
        ::testing::HasSubstr("48.0 MiB allocated of 64.0 MiB reserved, 3 gaps, the largest 8.0 MiB")
    );
    EXPECT_THAT(report.ToString(), ::testing::HasSubstr("uploads      32.0 MiB in 1"));
    EXPECT_THAT(report.ToString(), ::testing::Not(::testing::HasSubstr("driver")));

    report.driver_memory = 12 << 20;
    EXPECT_THAT(report.ToString(), ::testing::HasSubstr("Held by the driver, 12.0 MiB"));
}

TEST_F(DEVICE_memory_report, rejects_an_empty_label)
{
    EXPECT_THROW(ScopedMemoryLabel(""), ArgumentError);
}
