// SPDX-License-Identifier: BSD-3-Clause

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Capture.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "chrono_compute/runtime/module/Launch.h"
#include "chrono_compute/runtime/module/Module.h"
#include "support/DeviceTest.h"
#include "utest_ARRAY_array_kernels.h"

using namespace chrono_compute;

namespace {

constexpr const char* source = R"slang(
#include "chrono_compute/runtime/array/AppendArrayView.h"
#include "chrono_compute/runtime/atomics/Atomics.slang"

[shader("compute")]
[numthreads(64, 1, 1)]
void AppendPairs(uniform AppendArrayView<Vec3> list, uniform int thread_count, uint3 thread: SV_DispatchThreadID)
{
    int i = int(thread.x);
    if (i >= thread_count)
        return;

    for (int item = 0; item < i % 3; ++item)
        Append(list, Vec3(i, item, 0.5f));
}

[shader("compute")]
[numthreads(4, 4, 1)]
void AppendCells(uniform AppendArrayView<Vec2i> list, uint3 cell: SV_DispatchThreadID)
{
    Append(list, Vec2i(int(cell.x), int(cell.y)));
}

[shader("compute")]
[numthreads(64, 1, 1)]
void AppendItem<T>(uniform AppendArrayView<T> list, uniform ArrayView<T> items, uint3 thread: SV_DispatchThreadID)
{
    if (int(thread.x) < Length(items))
        Append(list, items[int(thread.x)]);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void AppendAndSum(uniform AppendArrayView<int> list, uniform ArrayView<float> sum, uint3 thread: SV_DispatchThreadID)
{
    Append(list, int(thread.x));
    AtomicAdd(sum, 0, 1.0f);
}

[shader("compute")]
[numthreads(4, 1, 1)]
void AppendThree(uniform AppendArrayView<int> list, uint3 thread: SV_DispatchThreadID)
{
    for (int item = 0; item < 3; ++item)
        Append(list, 3 * int(thread.x) + item);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void AppendTwice(uniform AppendArrayView<int> first, uniform AppendArrayView<int> second)
{
    Append(first, 1);
    Append(second, 2);
}
)slang";

const Module& GetModule()
{
    static const Module module(source);
    return module;
}

std::vector<int32_t> CountUp(int32_t count)
{
    std::vector<int32_t> values;
    for (int32_t value = 0; value < count; ++value)
        values.push_back(value);
    return values;
}

class ARRAY_appendable : public DeviceTest {
  protected:
    template <typename T>
    static Array<T> MakeAppendable(int32_t capacity)
    {
        return Zeros<T>({capacity}, GetStream()).WithCount(GetStream());
    }

    static int32_t ReadCount(const AnyArray& array)
    {
        return Array<int32_t>(*array.GetCount()).List(GetStream()).front();
    }

    template <typename T>
    static std::vector<T> ListItems(const Array<T>& array)
    {
        std::vector<T> items = array.List(GetStream());
        items.resize(std::min(static_cast<size_t>(ReadCount(array)), items.size()));
        return items;
    }
};

class ARRAY_appendable_in_order : public ARRAY_appendable {
  private:
    ScopedDeviceConfig m_config = {GetDevice(), {Determinism::RunToRun}};
};

}  // namespace

TEST_F(ARRAY_appendable, holds_every_item_once)
{
    constexpr int32_t item_count = 640;
    const Array<int32_t> list = MakeAppendable<int32_t>(1000);
    const Array<int32_t> items(CountUp(item_count), GetStream());

    Launch(GetModule().GetKernel("AppendItem"), {item_count, 1, 1}, {list, items}, GetStream());

    std::vector<int32_t> found = ListItems(list);
    std::sort(found.begin(), found.end());
    EXPECT_EQ(found, CountUp(item_count));
}

TEST_F(ARRAY_appendable, counts_items_beyond_its_capacity_without_storing_them)
{
    const Array<int32_t> list = MakeAppendable<int32_t>(100);
    const Array<int32_t> items(CountUp(640), GetStream());

    Launch(GetModule().GetKernel("AppendItem"), {640, 1, 1}, {list, items}, GetStream());

    EXPECT_EQ(ReadCount(list), 640);
}

TEST_F(ARRAY_appendable, takes_items_from_kernels_compiled_at_build_time)
{
    const Array<int32_t> list = MakeAppendable<int32_t>(64);

    Launch(array_test::AppendEven, {64, 1, 1}, {list}, GetStream());

    std::vector<int32_t> found = ListItems(list);
    std::sort(found.begin(), found.end());
    ASSERT_EQ(found.size(), 32u);
    EXPECT_EQ(found.back(), 62);
}

TEST_F(ARRAY_appendable, starts_over_after_a_clear)
{
    Array<int32_t> list = MakeAppendable<int32_t>(64);
    const Array<int32_t> item({7}, GetStream());
    const Kernel append = GetModule().GetKernel("AppendItem");

    Launch(append, {1, 1, 1}, {list, item}, GetStream());
    list.GetCount()->Zero(GetStream());
    EXPECT_EQ(ReadCount(list), 0);
    Launch(append, {1, 1, 1}, {list, item}, GetStream());

    EXPECT_EQ(ListItems(list), std::vector<int32_t>{7});
}

TEST_F(ARRAY_appendable, reads_like_any_other_array_in_kernels)
{
    const Array<int32_t> list = MakeAppendable<int32_t>(1);
    const Kernel append = GetModule().GetKernel("AppendItem");
    Launch(append, {1, 1, 1}, {list, Array<int32_t>({7}, GetStream())}, GetStream());

    const Array<int32_t> copied = MakeAppendable<int32_t>(2);
    Launch(append, {1, 1, 1}, {copied, list}, GetStream());

    EXPECT_EQ(ListItems(copied), std::vector<int32_t>{7});
}

TEST_F(ARRAY_appendable, clones_with_a_count_of_their_own_and_slices_without_one)
{
    const Array<int32_t> list = MakeAppendable<int32_t>(4);
    const Array<int32_t> item({7}, GetStream());
    const Kernel append = GetModule().GetKernel("AppendItem");
    Launch(append, {1, 1, 1}, {list, item}, GetStream());

    const Array<int32_t> clone = Clone(list, GetStream());
    Launch(append, {1, 1, 1}, {list, item}, GetStream());

    EXPECT_EQ(ListItems(clone), std::vector<int32_t>{7});
    EXPECT_EQ(ReadCount(list), 2);
    EXPECT_FALSE((list[ArraySlice{0, 2}].IsAppendable()));
}

TEST_F(ARRAY_appendable, rejects_arrays_it_cannot_append_to)
{
    const Stream stream = GetStream();
    const Array<float> plain = Zeros<float>({8}, stream);

    EXPECT_THROW(Zeros<float>({0}, stream).WithCount(stream), ArgumentError);
    EXPECT_THROW(Zeros<uint8_t>({8}, stream).WithCount(stream), ArgumentError);
    EXPECT_THROW((Zeros<float, 2>({2, 2}, stream).WithCount(stream)), ArgumentError);
    EXPECT_THROW((plain[ArraySlice{0, 8, 2}].WithCount(stream)), ArgumentError);
    EXPECT_THROW(plain.WithGrad(stream).WithCount(stream), ArgumentError);
    EXPECT_THROW(plain.WithCount(stream).WithGrad(stream), ArgumentError);
    EXPECT_THROW(
        Launch(GetModule().GetKernel("AppendItem"), {1, 1, 1}, {plain, plain}, stream),
        ArgumentError
    );
}

TEST_F(ARRAY_appendable_in_order, follows_the_order_of_threads_and_of_their_appends)
{
    constexpr int32_t thread_count = 20000;
    std::vector<float> expected;
    for (int32_t thread = 0; thread < thread_count; ++thread)
        for (int32_t item = 0; item < thread % 3; ++item)
            expected.insert(
                expected.end(), {static_cast<float>(thread), static_cast<float>(item), 0.5f}
            );
    const Array<Vec3> list = MakeAppendable<Vec3>(2 * thread_count);

    Launch(
        GetModule().GetKernel("AppendPairs"),
        {thread_count, 1, 1},
        {list, thread_count},
        GetStream()
    );

    std::vector<float> found;
    for (const Vec3& item : ListItems(list))
        found.insert(found.end(), {item.x, item.y, item.z});
    EXPECT_EQ(found, expected);
}

TEST_F(ARRAY_appendable_in_order, orders_two_dimensional_launches_by_row)
{
    constexpr int32_t columns = 32;
    constexpr int32_t rows = 16;
    const Array<Vec2i> list = MakeAppendable<Vec2i>(columns * rows);

    Launch(GetModule().GetKernel("AppendCells"), {columns, rows, 1}, {list}, GetStream());

    std::vector<int32_t> cells;
    for (const Vec2i& cell : ListItems(list))
        cells.push_back(cell.y * columns + cell.x);
    EXPECT_EQ(cells, CountUp(columns * rows));
}

TEST_F(ARRAY_appendable_in_order, keeps_items_of_earlier_launches_in_front)
{
    const Array<int32_t> list = MakeAppendable<int32_t>(1000);
    const Kernel append = GetModule().GetKernel("AppendItem");
    std::vector<int32_t> expected = CountUp(300);
    std::reverse(expected.begin(), expected.end());

    Launch(append, {300, 1, 1}, {list, Array<int32_t>(expected, GetStream())}, GetStream());
    Launch(append, {200, 1, 1}, {list, Array<int32_t>(CountUp(200), GetStream())}, GetStream());

    const std::vector<int32_t> later = CountUp(200);
    expected.insert(expected.end(), later.begin(), later.end());
    EXPECT_EQ(ListItems(list), expected);
}

TEST_F(ARRAY_appendable_in_order, keeps_the_items_of_the_first_threads_when_it_runs_out_of_room)
{
    constexpr int32_t capacity = 100;
    const Array<int32_t> list = MakeAppendable<int32_t>(capacity);
    const Array<int32_t> items(CountUp(640), GetStream());
    const Kernel append = GetModule().GetKernel("AppendItem");
    std::vector<int32_t> expected = CountUp(30);
    const std::vector<int32_t> later = CountUp(capacity - 30);
    expected.insert(expected.end(), later.begin(), later.end());

    Launch(append, {30, 1, 1}, {list, Array<int32_t>(CountUp(30), GetStream())}, GetStream());
    Launch(append, {640, 1, 1}, {list, items}, GetStream());
    EXPECT_EQ(ListItems(list), expected);

    Launch(append, {640, 1, 1}, {list, items}, GetStream());
    EXPECT_EQ(ListItems(list), expected);
    EXPECT_EQ(ReadCount(list), 30 + 640 + 640);
}

TEST_F(ARRAY_appendable_in_order, reports_more_items_than_it_can_order)
{
    constexpr int32_t item_count = 12;
    const Kernel append = GetModule().GetKernel("AppendThree");

    const Array<int32_t> cramped = MakeAppendable<int32_t>(2);
    Launch(append, {4, 1, 1}, {cramped}, GetStream());
    EXPECT_THROW(GetStream().Synchronize(), ArgumentError);

    const Array<int32_t> roomy = MakeAppendable<int32_t>(item_count);
    Launch(append, {4, 1, 1}, {roomy}, GetStream());
    EXPECT_NO_THROW(GetStream().Synchronize());
    EXPECT_EQ(ListItems(roomy), CountUp(item_count));
}

TEST_F(ARRAY_appendable_in_order, reports_items_a_replay_cannot_order)
{
    const Array<int32_t> list = MakeAppendable<int32_t>(2);

    ScopedCapture capture(GetStream());
    Launch(GetModule().GetKernel("AppendThree"), {4, 1, 1}, {list}, GetStream());
    const Graph graph = capture.End();

    CaptureLaunch(graph, GetStream());
    EXPECT_THROW(GetStream().Synchronize(), ArgumentError);
}

TEST_F(ARRAY_appendable_in_order, sorts_next_to_deterministic_sums)
{
    const Array<int32_t> list = MakeAppendable<int32_t>(256);
    const Array<float> sum = Zeros<float>({1}, GetStream());

    Launch(GetModule().GetKernel("AppendAndSum"), {256, 1, 1}, {list, sum}, GetStream());

    EXPECT_EQ(ListItems(list), CountUp(256));
    EXPECT_EQ(sum.List(GetStream()), std::vector<float>{256.0f});
}

TEST_F(ARRAY_appendable_in_order, replays_from_a_graph_as_it_runs_eagerly)
{
    constexpr int32_t item_count = 640;
    constexpr int32_t capacity = 600;
    Array<int32_t> list = MakeAppendable<int32_t>(capacity);
    const Array<int32_t> items(CountUp(item_count), GetStream());

    ScopedCapture capture(GetStream());
    list.GetCount()->Zero(GetStream());
    Launch(GetModule().GetKernel("AppendItem"), {item_count, 1, 1}, {list, items}, GetStream());
    const Graph graph = capture.End();

    CaptureLaunch(graph, GetStream());
    CaptureLaunch(graph, GetStream());
    EXPECT_EQ(ListItems(list), CountUp(capacity));
}

TEST_F(ARRAY_appendable_in_order, refuses_one_array_given_twice)
{
    const Array<int32_t> list = MakeAppendable<int32_t>(8);

    EXPECT_THROW(
        Launch(GetModule().GetKernel("AppendTwice"), {1, 1, 1}, {list, list}, GetStream()),
        ArgumentError
    );
}
