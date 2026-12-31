// SPDX-License-Identifier: BSD-3-Clause

#include <array>
#include <cstdint>
#include <limits>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Capture.h"
#include "chrono_compute/runtime/device/LaunchSize.h"
#include "chrono_compute/runtime/module/Launch.h"
#include "chrono_compute/runtime/module/Module.h"
#include "support/DeviceTest.h"

using namespace chrono_compute;

namespace {

using DEVICE_launch_size = DeviceTest;

constexpr const char* source = R"slang(
#include "chrono_compute/runtime/types/ArrayView.h"

[shader("compute")]
[numthreads(1, 1, 1)]
void CountUp(uniform ArrayView<int> values, uint3 thread: SV_DispatchThreadID)
{
    values[int(thread.x)] = int(thread.x) + 1;
}

[shader("compute")]
[numthreads(4, 1, 1)]
void CountUpTo(uniform ArrayView<int> values, uniform ArrayView<int> count, uint3 thread: SV_DispatchThreadID)
{
    int index = int(thread.x);
    if (index < min(count[0], values.shape[0]))
        values[index] = index + 1;
}
)slang";

}  // namespace

TEST(DEVICE_launch_size_values, cover_items_along_the_first_axis)
{
    const std::array<uint32_t, 3>& dim = LaunchSize(5);

    EXPECT_EQ(dim, (std::array<uint32_t, 3>{5, 1, 1}));
    EXPECT_THROW(LaunchSize(-1), ArgumentError);
    EXPECT_THROW(LaunchSize(int64_t{1} << 32), ArgumentError);
}

TEST_F(DEVICE_launch_size, launches_a_thread_per_item)
{
    const Array<int32_t> values = Zeros<int32_t>({4}, GetStream());
    const Module module(source);

    Launch(module.GetKernel("CountUp"), 3, {values}, GetStream());

    EXPECT_EQ(values.List(GetStream()), (std::vector<int32_t>{1, 2, 3, 0}));
}

TEST_F(DEVICE_launch_size, refuses_more_groups_than_the_device_runs)
{
    const uint32_t largest = GetDevice().GetBackend().GetInfo().largest_group_count[1];
    if (largest == std::numeric_limits<uint32_t>::max())
        GTEST_SKIP() << "Needs a limit on groups";
    const Module module(source);

    EXPECT_THROW(
        Launch(
            module.GetKernel("CountUp"),
            {1, largest + 1, 1},
            {Zeros<int32_t>({1}, GetStream())},
            GetStream()
        ),
        ArgumentError
    );
}

TEST_F(DEVICE_launch_size, runs_as_many_items_as_a_count_on_the_device)
{
    const Kernel kernel = Module(source).GetKernel("CountUpTo");
    const std::vector<std::vector<int32_t>> expected = {
        {0, 0, 0, 0, 0, 0}, {0, 0, 0, 0, 0, 0}, {1, 2, 3, 4, 5, 0}, {1, 2, 3, 4, 5, 6}
    };
    const std::vector<int32_t> counts = {-1, 0, 5, 9};

    for (size_t index = 0; index < counts.size(); ++index)
    {
        const Array<int32_t> values = Zeros<int32_t>({6}, GetStream());
        const Array<int32_t> count(std::vector<int32_t>{counts[index]}, GetStream());

        Launch(kernel, LimitLaunch(6, count), {values, count}, GetStream());

        EXPECT_EQ(values.List(GetStream()), expected[index]) << counts[index] << " items";
    }
}

TEST_F(DEVICE_launch_size, skips_groups_past_the_count)
{
    const Array<int32_t> values = Zeros<int32_t>({4}, GetStream());
    const Array<int32_t> count(std::vector<int32_t>{2}, GetStream());

    Launch(Module(source).GetKernel("CountUp"), LimitLaunch(4, count), {values}, GetStream());

    EXPECT_EQ(values.List(GetStream()), (std::vector<int32_t>{1, 2, 0, 0}));
}

TEST_F(DEVICE_launch_size, reads_each_count_again_on_every_replay)
{
    const Kernel kernel = Module(source).GetKernel("CountUp");
    Array<int32_t> first = Zeros<int32_t>({3}, GetStream());
    Array<int32_t> second = Zeros<int32_t>({3}, GetStream());
    Array<int32_t> first_count(std::vector<int32_t>{1}, GetStream());
    Array<int32_t> second_count(std::vector<int32_t>{1}, GetStream());
    CaptureBegin(GetStream());
    first.Zero(GetStream());
    second.Zero(GetStream());
    Launch(kernel, LimitLaunch(3, first_count), {first}, GetStream());
    Launch(kernel, LimitLaunch(3, second_count), {second}, GetStream());
    const Graph graph = CaptureEnd(GetStream());

    const std::vector<std::vector<int32_t>> expected = {{0, 0, 0}, {1, 0, 0}, {1, 2, 0}, {1, 2, 3}};
    for (const auto& [first_items, second_items] :
         std::vector<std::array<int32_t, 2>>{{2, 3}, {0, 1}, {3, 0}})
    {
        first_count.Fill(first_items, GetStream());
        second_count.Fill(second_items, GetStream());
        CaptureLaunch(graph, GetStream());

        EXPECT_EQ(first.List(GetStream()), expected[first_items]);
        EXPECT_EQ(second.List(GetStream()), expected[second_items]);
    }
}

TEST_F(DEVICE_launch_size, skips_groups_past_the_count_inside_a_met_condition)
{
    const Kernel kernel = Module(source).GetKernel("CountUp");
    const Array<int32_t> values = Zeros<int32_t>({4}, GetStream());
    const Array<int32_t> count(std::vector<int32_t>{2}, GetStream());
    const Array<int32_t> condition(std::vector<int32_t>{1}, GetStream());
    CaptureBegin(GetStream());
    CaptureIf(
        {condition.GetBuffer(), condition.GetOffset()},
        [&] { Launch(kernel, LimitLaunch(4, count), {values}, GetStream()); },
        {},
        GetStream()
    );
    CaptureLaunch(CaptureEnd(GetStream()), GetStream());

    EXPECT_EQ(values.List(GetStream()), (std::vector<int32_t>{1, 2, 0, 0}));
}

TEST_F(DEVICE_launch_size, runs_nothing_inside_an_unmet_condition)
{
    const Kernel kernel = Module(source).GetKernel("CountUpTo");
    const Array<int32_t> values = Zeros<int32_t>({6}, GetStream());
    const Array<int32_t> count(std::vector<int32_t>{6}, GetStream());
    const Array<int32_t> condition = Zeros<int32_t>({1}, GetStream());
    CaptureBegin(GetStream());
    CaptureIf(
        {condition.GetBuffer(), condition.GetOffset()},
        [&] { Launch(kernel, LimitLaunch(6, count), {values, count}, GetStream()); },
        {},
        GetStream()
    );
    CaptureLaunch(CaptureEnd(GetStream()), GetStream());

    EXPECT_EQ(values.List(GetStream()), std::vector<int32_t>(6, 0));
}

TEST_F(DEVICE_launch_size, launches_independent_kernels_together)
{
    const Kernel kernel = Module(source).GetKernel("CountUp");
    const Array<int32_t> first = Zeros<int32_t>({3}, GetStream());
    const Array<int32_t> second = Zeros<int32_t>({3}, GetStream());

    LaunchTogether(
        {{kernel, 0, {first}}, {kernel, 3, {first}}, {kernel, 2, {second}}}, GetStream()
    );

    EXPECT_EQ(first.List(GetStream()), (std::vector<int32_t>{1, 2, 3}));
    EXPECT_EQ(second.List(GetStream()), (std::vector<int32_t>{1, 2, 0}));
}
