// SPDX-License-Identifier: BSD-3-Clause

#include <cstdint>
#include <future>
#include <memory>
#include <thread>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Capture.h"
#include "chrono_compute/runtime/device/Event.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "support/DeviceTest.h"

using namespace chrono_compute;

using DEVICE_stream = DeviceTest;

namespace {

constexpr int32_t value_count = 1 << 20;

}  // namespace

TEST_F(DEVICE_stream, runs_work_of_its_own)
{
    const Stream stream(GetDevice());

    const Array<int32_t> values = Full<int32_t>({3}, 7, stream);

    EXPECT_EQ(values.List(stream), (std::vector<int32_t>{7, 7, 7}));
    EXPECT_EQ(stream.GetDevice(), GetDevice());
    EXPECT_NE(stream, GetStream());
}

TEST_F(DEVICE_stream, is_complete_only_once_its_work_is_done)
{
    const Stream stream(GetDevice());
    EXPECT_TRUE(stream.IsComplete());

    Zeros<int32_t>({4}, stream);
    EXPECT_FALSE(stream.IsComplete());

    stream.Synchronize();
    EXPECT_TRUE(stream.IsComplete());
}

TEST_F(DEVICE_stream, sees_work_of_another_stream_after_waiting_for_its_event)
{
    const Stream producer(GetDevice());
    const Stream consumer(GetDevice());
    const Array<int32_t> source = Full<int32_t>({value_count}, 5, producer);
    const Event filled = producer.RecordEvent();

    consumer.WaitEvent(filled);
    const Array<int32_t> copy = Clone(source, consumer);

    EXPECT_EQ(copy.List(consumer), std::vector<int32_t>(value_count, 5));
}

TEST_F(DEVICE_stream, sees_work_of_another_stream_after_waiting_for_the_stream)
{
    const Stream producer(GetDevice());
    const Stream consumer(GetDevice());
    const Array<int32_t> source = Full<int32_t>({value_count}, 9, producer);

    consumer.WaitStream(producer);
    const Array<int32_t> copy = Clone(source, consumer);

    EXPECT_EQ(copy.List(consumer), std::vector<int32_t>(value_count, 9));
}

TEST_F(DEVICE_stream, keeps_freed_arrays_alive_until_every_stream_is_past_them)
{
    const Stream producer(GetDevice());
    const Stream consumer(GetDevice());
    Array<int32_t> result = Empty<int32_t>({value_count}, GetDevice());
    {
        const Array<int32_t> scratch = Full<int32_t>({value_count}, 3, producer);
        consumer.WaitStream(producer);
        Copy(result, scratch, consumer);
    }

    Zeros<int32_t>({value_count}, producer);
    producer.Synchronize();

    EXPECT_EQ(result.List(consumer), std::vector<int32_t>(value_count, 3));
}

TEST_F(DEVICE_stream, makes_its_stream_current_within_its_scope)
{
    const Stream stream(GetDevice());

    {
        const ScopedStream scope(stream);
        EXPECT_EQ(GetDevice().GetStream(), stream);
    }

    EXPECT_NE(GetDevice().GetStream(), stream);
}

TEST_F(DEVICE_stream, sees_work_of_the_previous_stream_after_entering_its_scope)
{
    const Array<int32_t> values = Full<int32_t>({3}, 4, GetStream());
    const Stream stream(GetDevice());

    const ScopedStream scope(stream);

    EXPECT_EQ(values.List(stream), std::vector<int32_t>(3, 4));
}

TEST_F(DEVICE_stream, hands_its_work_to_the_previous_stream_when_syncing_on_exit)
{
    Array<int32_t> values = Zeros<int32_t>({3}, GetStream());
    const Stream stream(GetDevice());

    {
        const ScopedStream scope(stream, ScopedStreamOptions{true, true});
        values.Fill(6, stream);
    }

    EXPECT_EQ(values.List(GetStream()), std::vector<int32_t>(3, 6));
}

TEST_F(DEVICE_stream, reports_the_queue_kind_and_priority_it_was_given)
{
    const Stream copies(GetDevice(), {QueueKind::Copy, 0});
    const Stream urgent(GetDevice(), {QueueKind::Compute, -1});
    const Stream normal(GetDevice(), {QueueKind::Compute, 0});

    EXPECT_EQ(copies.GetQueueKind(), QueueKind::Copy);
    EXPECT_EQ(GetStream().GetQueueKind(), QueueKind::Compute);
    EXPECT_LE(urgent.GetPriority(), normal.GetPriority());
    EXPECT_EQ(normal.GetPriority(), 0);
}

TEST_F(DEVICE_stream, uploads_on_a_copy_stream_for_a_compute_stream_to_read)
{
    const Stream copies(GetDevice(), {QueueKind::Copy, 0});
    const Stream compute(GetDevice());
    Array<int32_t> values = Empty<int32_t>({value_count}, GetDevice());

    Copy(values, std::vector<int32_t>(value_count, 8), copies);
    compute.WaitStream(copies);
    const Array<int32_t> copy = Clone(values, compute);

    EXPECT_EQ(copy.List(compute), std::vector<int32_t>(value_count, 8));
}

TEST_F(DEVICE_stream, rejects_kernels_on_a_copy_stream)
{
    const Stream copies(GetDevice(), {QueueKind::Copy, 0});

    EXPECT_THROW(Zeros<int32_t>({4}, copies), UnsupportedError);
}

TEST_F(DEVICE_stream, replays_a_graph_only_on_its_queue_kind)
{
    const Stream compute(GetDevice());
    const Stream copies(GetDevice(), {QueueKind::Copy, 0});
    Array<int32_t> values = Zeros<int32_t>({4}, compute);

    CaptureBegin(compute);
    values.Fill(3, compute);
    const Graph graph = CaptureEnd(compute);

    EXPECT_THROW(CaptureLaunch(graph, copies), ArgumentError);
}

TEST_F(DEVICE_stream, runs_a_stream_on_each_of_several_threads)
{
    constexpr int thread_count = 4;
    constexpr int round_count = 8;
    const auto fill_and_read = [&](int32_t value) {
        const Stream stream(GetDevice());
        std::vector<int32_t> read;
        for (int round = 0; round < round_count; ++round)
        {
            const Array<int32_t> filled = Full<int32_t>({value_count}, value, stream);
            read = Clone(filled, stream).List(stream);
        }
        return read;
    };

    std::vector<std::future<std::vector<int32_t>>> results;
    for (int32_t value = 0; value < thread_count; ++value)
        results.push_back(std::async(std::launch::async, fill_and_read, value));

    for (int32_t value = 0; value < thread_count; ++value)
        EXPECT_EQ(results[value].get(), std::vector<int32_t>(value_count, value));
}

TEST_F(DEVICE_stream, keeps_the_current_stream_of_each_thread_apart)
{
    const Stream stream(GetDevice());
    const ScopedStream scope(stream);

    const Stream other_thread_stream =
        std::async(std::launch::async, [&] { return GetDevice().GetStream(); }).get();

    EXPECT_EQ(GetDevice().GetStream(), stream);
    EXPECT_NE(other_thread_stream, stream);
}

TEST_F(DEVICE_stream, completes_flushed_work_without_synchronizing)
{
    const Stream stream(GetDevice());
    Zeros<int32_t>({4}, stream);

    stream.Flush();
    while (!stream.IsComplete())
        std::this_thread::yield();

    EXPECT_TRUE(stream.IsComplete());
}

TEST_F(DEVICE_stream, rejects_flushing_while_capturing)
{
    const Stream stream(GetDevice());

    CaptureBegin(stream);
    EXPECT_THROW(stream.Flush(), UnsupportedError);
    CaptureEnd(stream);
}

TEST_F(DEVICE_stream, reports_the_queue_access_it_was_given)
{
    const Stream shared(GetDevice());

    EXPECT_EQ(shared.GetQueueAccess(), QueueAccess::Shared);
}

TEST_F(DEVICE_stream, releases_a_resource_that_retires_another)
{
    const Stream stream(GetDevice());
    bool is_released = false;
    const auto release = [&](const void*) {
        GetDevice().RetireResource(std::make_shared<int>(0));
        is_released = true;
    };
    GetDevice().RetireResource(std::shared_ptr<const void>(&is_released, release));

    GetDevice().Synchronize();

    EXPECT_TRUE(is_released);
}
