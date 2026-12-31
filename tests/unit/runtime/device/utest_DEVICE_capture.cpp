// SPDX-License-Identifier: BSD-3-Clause

#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Capture.h"
#include "chrono_compute/runtime/device/Event.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/utils/Scan.h"
#include "support/DeviceTest.h"

using namespace chrono_compute;

using DEVICE_capture = DeviceTest;

namespace {

const std::vector<int32_t> counts = {3, 1, 4, 1, 5, 9, 2, 6};

void SumCounts(const Array<int32_t>& sums, const Stream& stream)
{
    Array<int32_t> values = Empty<int32_t>({static_cast<int32_t>(counts.size())}, sums.GetDevice());
    values.Assign(counts, stream);
    utils::ArrayScan(values, sums, stream);
}

CaptureCondition ConditionAt(const Array<int32_t>& flag)
{
    return {flag.GetBuffer(), flag.GetOffset()};
}

void MarkPickedBranch(const Array<int32_t>& flag, Array<int32_t>& picked, const Stream& stream)
{
    CaptureIf(
        ConditionAt(flag), [&] { picked.Fill(1, stream); }, [&] { picked.Fill(2, stream); }, stream
    );
}

void ShiftWhileLeading(const Array<int32_t>& cells, int32_t max_iterations, const Stream& stream)
{
    const size_t shifted = cells.GetSize() - 1;
    const Array<int32_t> scratch =
        Empty<int32_t>({static_cast<int32_t>(shifted)}, cells.GetDevice());

    const auto shift = [&] {
        Copy(scratch, cells, stream, 0, 1, shifted);
        Copy(cells, scratch, stream, 0, 0, shifted);
    };
    CaptureWhile(ConditionAt(cells), shift, max_iterations, stream);
}

}  // namespace

TEST_F(DEVICE_capture, replays_the_same_results_as_running_eagerly)
{
    const Stream stream(GetDevice());
    const Array<int32_t> eager = Empty<int32_t>({static_cast<int32_t>(counts.size())}, GetDevice());
    const Array<int32_t> replayed = Zeros<int32_t>({static_cast<int32_t>(counts.size())}, stream);
    SumCounts(eager, stream);

    CaptureBegin(stream);
    SumCounts(replayed, stream);
    const Graph graph = CaptureEnd(stream);

    EXPECT_EQ(replayed.List(stream), std::vector<int32_t>(counts.size(), 0));
    CaptureLaunch(graph, stream);
    EXPECT_EQ(replayed.List(stream), eager.List(stream));
}

TEST_F(DEVICE_capture, runs_again_on_every_launch)
{
    const Stream stream(GetDevice());
    Array<int32_t> value = Zeros<int32_t>({1}, stream);

    CaptureBegin(stream);
    value.Fill(1, stream);
    const Graph graph = CaptureEnd(stream);

    CaptureLaunch(graph, stream);
    EXPECT_EQ(value.List(stream), std::vector<int32_t>{1});
    value.Fill(5, stream);
    CaptureLaunch(graph, stream);
    EXPECT_EQ(value.List(stream), std::vector<int32_t>{1});
}

TEST_F(DEVICE_capture, uploads_the_host_values_seen_while_capturing)
{
    const Stream stream(GetDevice());
    Array<int32_t> values = Zeros<int32_t>({2}, stream);
    std::vector<int32_t> host = {1, 2};

    CaptureBegin(stream);
    values.Assign(host, stream);
    const Graph graph = CaptureEnd(stream);
    host = {7, 8};
    CaptureLaunch(graph, stream);

    EXPECT_EQ(values.List(stream), (std::vector<int32_t>{1, 2}));
}

TEST_F(DEVICE_capture, refuses_work_that_needs_the_host_while_capturing)
{
    const Stream stream(GetDevice());
    const Array<int32_t> values = Zeros<int32_t>({2}, stream);

    CaptureBegin(stream);
    EXPECT_TRUE(stream.IsCapturing());
    EXPECT_THROW(values.List(stream), UnsupportedError);
    EXPECT_THROW(stream.Synchronize(), UnsupportedError);
    EXPECT_THROW(stream.RecordEvent(), UnsupportedError);
    CaptureEnd(stream);

    EXPECT_FALSE(stream.IsCapturing());
    EXPECT_THROW(CaptureEnd(stream), ArgumentError);
}

TEST_F(DEVICE_capture, ends_a_scoped_capture_into_a_graph)
{
    const Stream stream(GetDevice());
    Array<int32_t> value = Zeros<int32_t>({1}, stream);

    ScopedCapture capture(stream);
    value.Fill(3, stream);
    const Graph graph = capture.End();

    EXPECT_FALSE(stream.IsCapturing());
    CaptureLaunch(graph, stream);
    EXPECT_EQ(value.List(stream), std::vector<int32_t>{3});
}

TEST_F(DEVICE_capture, abandons_a_scoped_capture_that_never_ends)
{
    const Stream stream(GetDevice());
    Array<int32_t> value = Zeros<int32_t>({1}, stream);

    {
        const ScopedCapture capture(stream);
        value.Fill(3, stream);
    }

    EXPECT_FALSE(stream.IsCapturing());
    EXPECT_EQ(value.List(stream), std::vector<int32_t>{0});
}

TEST_F(DEVICE_capture, picks_the_branch_its_condition_holds_at_launch)
{
    const Stream stream(GetDevice());
    Array<int32_t> flag = Zeros<int32_t>({1}, stream);
    Array<int32_t> eager = Zeros<int32_t>({1}, stream);
    Array<int32_t> replayed = Zeros<int32_t>({1}, stream);

    CaptureBegin(stream);
    MarkPickedBranch(flag, replayed, stream);
    const Graph graph = CaptureEnd(stream);

    for (const int32_t condition : {0, 7})
    {
        flag.Fill(condition, stream);
        MarkPickedBranch(flag, eager, stream);
        CaptureLaunch(graph, stream);

        const int32_t expected_branch = condition != 0 ? 1 : 2;
        EXPECT_EQ(eager.List(stream), std::vector<int32_t>{expected_branch});
        EXPECT_EQ(replayed.List(stream), eager.List(stream)) << "condition " << condition;
    }
}

TEST_F(DEVICE_capture, gates_copies_and_uploads_inside_a_branch)
{
    const Stream stream(GetDevice());
    Array<int32_t> flag = Zeros<int32_t>({1}, stream);
    Array<int32_t> uploaded = Zeros<int32_t>({3}, stream);
    Array<int8_t> bytes = Zeros<int8_t>({4}, stream);
    const Array<int8_t> source(std::vector<int8_t>{1, 2, 3, 4}, stream);

    CaptureBegin(stream);
    const auto write = [&] {
        uploaded.Assign({4, 5, 6}, stream);
        Copy(bytes, source, stream, 1, 0, 3);
    };
    CaptureIf(ConditionAt(flag), write, {}, stream);
    const Graph graph = CaptureEnd(stream);

    CaptureLaunch(graph, stream);
    EXPECT_EQ(uploaded.List(stream), (std::vector<int32_t>{0, 0, 0}));
    EXPECT_EQ(bytes.List(stream), (std::vector<int8_t>{0, 0, 0, 0}));

    flag.Fill(1, stream);
    CaptureLaunch(graph, stream);
    EXPECT_EQ(uploaded.List(stream), (std::vector<int32_t>{4, 5, 6}));
    EXPECT_EQ(bytes.List(stream), (std::vector<int8_t>{0, 1, 2, 3}));
}

TEST_F(DEVICE_capture, repeats_a_loop_until_its_condition_clears)
{
    const Stream stream(GetDevice());
    const std::vector<int32_t> start = {1, 1, 1, 0, 5, 6};
    Array<int32_t> eager(start, stream);
    Array<int32_t> replayed(start, stream);

    CaptureBegin(stream);
    ShiftWhileLeading(replayed, 8, stream);
    const Graph graph = CaptureEnd(stream);

    ShiftWhileLeading(eager, 8, stream);
    CaptureLaunch(graph, stream);

    EXPECT_EQ(eager.List(stream), (std::vector<int32_t>{0, 5, 6, 6, 6, 6}));
    EXPECT_EQ(replayed.List(stream), eager.List(stream));
}

TEST_F(DEVICE_capture, stops_a_loop_after_its_iteration_limit)
{
    const Stream stream(GetDevice());
    const std::vector<int32_t> start = {1, 1, 1, 1, 2, 3};
    Array<int32_t> eager(start, stream);
    Array<int32_t> replayed(start, stream);

    CaptureBegin(stream);
    ShiftWhileLeading(replayed, 2, stream);
    const Graph graph = CaptureEnd(stream);

    ShiftWhileLeading(eager, 2, stream);
    CaptureLaunch(graph, stream);

    EXPECT_EQ(eager.List(stream), (std::vector<int32_t>{1, 1, 2, 3, 3, 3}));
    EXPECT_EQ(replayed.List(stream), eager.List(stream));
}

TEST_F(DEVICE_capture, skips_a_nested_branch_when_its_enclosing_branch_is_skipped)
{
    const Stream stream(GetDevice());
    Array<int32_t> outer = Zeros<int32_t>({1}, stream);
    const Array<int32_t> inner = Ones<int32_t>({1}, stream);
    Array<int32_t> nested = Zeros<int32_t>({1}, stream);
    Array<int32_t> after_nested = Zeros<int32_t>({1}, stream);

    CaptureBegin(stream);
    const auto run_outer = [&] {
        CaptureIf(ConditionAt(inner), [&] { nested.Fill(1, stream); }, {}, stream);
        after_nested.Fill(1, stream);
    };
    CaptureIf(ConditionAt(outer), run_outer, {}, stream);
    const Graph graph = CaptureEnd(stream);

    CaptureLaunch(graph, stream);
    EXPECT_EQ(nested.List(stream), std::vector<int32_t>{0});
    EXPECT_EQ(after_nested.List(stream), std::vector<int32_t>{0});

    outer.Fill(1, stream);
    CaptureLaunch(graph, stream);
    EXPECT_EQ(nested.List(stream), std::vector<int32_t>{1});
    EXPECT_EQ(after_nested.List(stream), std::vector<int32_t>{1});
}

TEST_F(DEVICE_capture, ends_a_branch_whose_body_throws)
{
    const Stream stream(GetDevice());
    const Array<int32_t> flag = Ones<int32_t>({1}, stream);

    CaptureBegin(stream);
    const auto fail = [] { throw ArgumentError("The body failed"); };
    EXPECT_THROW(CaptureIf(ConditionAt(flag), fail, {}, stream), ArgumentError);

    EXPECT_NO_THROW(CaptureEnd(stream));
}

TEST_F(DEVICE_capture, rejects_conditions_outside_their_buffer_and_empty_loops)
{
    const Stream stream(GetDevice());
    const Array<int32_t> flag = Zeros<int32_t>({1}, stream);
    const CaptureCondition past_end = {flag.GetBuffer(), sizeof(int32_t)};
    const CaptureCondition unaligned = {flag.GetBuffer(), 1};

    EXPECT_THROW(CaptureIf(past_end, {}, {}, stream), ArgumentError);
    EXPECT_THROW(CaptureIf(unaligned, {}, {}, stream), ArgumentError);
    EXPECT_THROW(CaptureWhile(ConditionAt(flag), [] {}, 0, stream), ArgumentError);
}
