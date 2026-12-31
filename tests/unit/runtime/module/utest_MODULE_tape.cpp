// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/array/tape/Tape.h"

#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/array/IndexedArray.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Capture.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/module/Launch.h"
#include "chrono_compute/runtime/module/Module.h"
#include "chrono_compute/runtime/utils/Scan.h"
#include "chrono_compute/spatial/bvh/Bvh.h"
#include "chrono_compute/spatial/hash_grid/HashGrid.h"
#include "chrono_compute/spatial/heightfield/Heightfield.h"
#include "chrono_compute/spatial/mesh/Mesh.h"
#include "chrono_compute/spatial/volume/Volume.h"
#include "support/DeviceTest.h"

using namespace chrono_compute;

namespace {

using MODULE_tape = DeviceTest;

constexpr const char* source = R"slang(
#include "chrono_compute/runtime/array/GradArrayView.h"

[Differentiable]
[shader("compute")]
[numthreads(64, 1, 1)]
void Square(uniform GradArrayView<float> values,
            uniform GradArrayView<float> squares,
            uint3 thread: SV_DispatchThreadID)
{
    int i = int(thread.x);
    if (i < Length(values))
        squares[i] = values[i] * values[i];
}

[Differentiable]
[shader("compute")]
[numthreads(64, 1, 1)]
void Sum(uniform GradArrayView<float> values,
         uniform GradArrayView<float> total,
         uint3 thread: SV_DispatchThreadID)
{
    int i = int(thread.x);
    if (i < Length(values))
        AtomicAdd(total, 0, values[i]);
}

[Differentiable]
[shader("compute")]
[numthreads(1, 1, 1)]
void ReadPlain(uniform ArrayView<float> values, uniform GradArrayView<float> total)
{
    total[0] = values[0];
}

[Differentiable]
[shader("compute")]
[numthreads(1, 1, 1)]
void SquareNextTo(uniform uint64_t structure, uniform GradArrayView<float> value, uniform GradArrayView<float> square)
{
    square[0] = value[0] * value[0];
}

[shader("compute")]
[numthreads(1, 1, 1)]
void Clear(uniform DevicePointer<float> value)
{
    *value = 0.0f;
}
)slang";

Kernel GetKernel(const std::string& name)
{
    static const Module module(source);
    return module.GetKernel(name);
}

void LaunchPair(
    const std::string& kernel,
    const AnyArray& input,
    const AnyArray& output,
    const Stream& stream
)
{
    const uint32_t thread_count = static_cast<uint32_t>(input.GetSize());
    Launch(GetKernel(kernel), {thread_count, 1, 1}, {input, output}, stream);
}

Array<float> Track(const std::vector<float>& values, const Stream& stream)
{
    return Array<float>(values, stream).WithGrad(stream);
}

std::vector<float> ListGrad(const AnyArray& array, const Stream& stream)
{
    return Array<float>(array.GetGrad()->Contiguous(stream).Flatten()).List(stream);
}

void SumSquares(const Array<float>& values, const Array<float>& loss, const Stream& stream)
{
    const Array<float> squares = ZerosLike(values, stream).WithGrad(stream);
    LaunchPair("Square", values, squares, stream);
    LaunchPair("Sum", squares, loss, stream);
}

std::vector<float> DifferentiateSum(
    const Array<float>& input,
    const std::function<AnyArray(const Stream&)>& transform,
    const Stream& stream
)
{
    const Array<float> loss = Track({0.0f}, stream);
    Tape tape;
    {
        const ScopedTape recording(tape);
        SumSquares(Array<float>(transform(stream)), loss, stream);
    }
    tape.Backward(loss);
    return ListGrad(input, stream);
}

std::string CatchArgumentError(const std::function<void()>& call)
{
    try
    {
        call();
    }
    catch (const ArgumentError& error)
    {
        return error.what();
    }
    return "";
}

std::string CatchWhileRecording(const std::function<void()>& call)
{
    Tape tape;
    const ScopedTape recording(tape);
    return CatchArgumentError(call);
}

class PointSet {
  public:
    explicit PointSet(Array<Vec3> points)
        : m_points(std::move(points))
    {
    }

    uint64_t GetId() const
    {
        return m_points.GetPtr().address;
    }

    const Device& GetDevice() const
    {
        return m_points.GetDevice();
    }

    StructureContents ListContents() const
    {
        return {{m_points}, {*m_revision}};
    }

    void MarkChanged()
    {
        ++*m_revision;
    }

  private:
    Array<Vec3> m_points;
    std::shared_ptr<uint64_t> m_revision = std::make_shared<uint64_t>(0);
};

void ExpectOverwriteError(
    const SpatialStructure& structure,
    const std::function<void()>& change,
    const Stream& stream
)
{
    const Array<float> value = Track({3.0f}, stream);
    const Array<float> square = Track({0.0f}, stream);
    Tape tape;
    {
        const ScopedTape recording(tape);
        Launch(GetKernel("SquareNextTo"), {1, 1, 1}, {structure, value, square}, stream);
    }

    tape.Backward(square);
    EXPECT_EQ(ListGrad(value, stream), std::vector<float>{6.0f});

    change();
    EXPECT_THROW(tape.Backward(square), OverwriteError);
}

}  // namespace

TEST_F(MODULE_tape, plays_launches_backwards_and_keeps_their_arrays_alive)
{
    const Array<float> values = Track({1.0f, -2.0f, 3.0f}, GetStream());
    const Array<float> loss = Track({0.0f}, GetStream());
    Tape tape;
    {
        const ScopedTape recording(tape);
        SumSquares(values, loss, GetStream());
    }

    tape.Backward(loss);

    EXPECT_EQ(loss.List(GetStream()), std::vector<float>{14.0f});
    EXPECT_EQ(ListGrad(values, GetStream()), (std::vector<float>{2.0f, -4.0f, 6.0f}));
}

TEST_F(MODULE_tape, starts_from_seeds_and_accumulates_until_zeroed)
{
    const Array<float> values = Track({1.0f, 2.0f}, GetStream());
    const Array<float> squares = Track({0.0f, 0.0f}, GetStream());
    const Array<float> seed({1.0f, 10.0f}, GetStream());
    Tape tape;
    {
        const ScopedTape recording(tape);
        LaunchPair("Square", values, squares, GetStream());
    }

    tape.Backward({{squares, seed}});
    tape.Backward({{squares, seed}});
    EXPECT_EQ(ListGrad(values, GetStream()), (std::vector<float>{4.0f, 80.0f}));

    tape.Zero();
    EXPECT_EQ(ListGrad(values, GetStream()), (std::vector<float>{0.0f, 0.0f}));

    tape.Reset();
    tape.Backward({{squares, seed}});
    EXPECT_EQ(ListGrad(values, GetStream()), (std::vector<float>{0.0f, 0.0f}));
}

TEST_F(MODULE_tape, replays_a_captured_training_step_as_it_runs_eagerly)
{
    const Array<float> values = Track({1.0f, -2.0f, 3.0f}, GetStream());
    const Array<float> loss = Track({0.0f}, GetStream());

    ScopedCapture capture(GetStream());
    Tape tape;
    {
        const ScopedTape recording(tape);
        SumSquares(values, loss, GetStream());
    }
    tape.Backward(loss);
    CaptureLaunch(capture.End(), GetStream());

    EXPECT_EQ(ListGrad(values, GetStream()), (std::vector<float>{2.0f, -4.0f, 6.0f}));
}

TEST_F(MODULE_tape, follows_clones_slices_and_reshaped_copies)
{
    const Array<float> values = Track({1.0f, 2.0f, 3.0f, 4.0f}, GetStream());
    const AnyArray& array = values;
    const std::vector<float> all = {2.0f, 4.0f, 6.0f, 8.0f};

    EXPECT_EQ(
        DifferentiateSum(
            values, [&](const Stream& stream) { return Clone(array, stream); }, GetStream()
        ),
        all
    );

    values.GetGrad()->Zero(GetStream());
    const auto copy_transposed = [&](const Stream& stream) {
        return array.Reshape({2, 2}).Transpose().Contiguous(stream).Flatten();
    };
    EXPECT_EQ(DifferentiateSum(values, copy_transposed, GetStream()), all);

    values.GetGrad()->Zero(GetStream());
    const auto copy_middle = [&](const Stream& stream) {
        const AnyArray part = Zeros({3}, dtype_for<float>, stream).WithGrad(stream);
        Copy(part, array, stream, 1, 2, 2);
        return part;
    };
    EXPECT_EQ(
        DifferentiateSum(values, copy_middle, GetStream()),
        (std::vector<float>{0.0f, 0.0f, 6.0f, 8.0f})
    );
}

TEST_F(MODULE_tape, stops_the_gradient_of_overwritten_elements)
{
    const Array<float> values = Track({1.0f, 2.0f, 3.0f, 4.0f}, GetStream());
    const AnyArray& array = values;
    const auto overwrite_parts = [&](const Stream& stream) {
        const AnyArray copy = Clone(array, stream);
        const float written = 9.0f;
        copy.Write(0, &written, 1, stream);
        copy[{ArraySlice{1, 2}}].Zero(stream);
        copy[{ArraySlice{2, 3}}].Fill(&written, stream);
        return copy;
    };

    EXPECT_EQ(
        DifferentiateSum(values, overwrite_parts, GetStream()),
        (std::vector<float>{0.0f, 0.0f, 0.0f, 8.0f})
    );
}

TEST_F(MODULE_tape, adds_double_gradients_of_every_component)
{
    const AnyArray points = Zeros({2}, dtype_for<Vec3d>, GetStream()).WithGrad(GetStream());
    const Array<Vec3d> seed({{1.0, 2.0, 3.0}, {4.0, 5.0, 6.0}}, GetStream());
    Tape tape;
    std::optional<AnyArray> clone;
    {
        const ScopedTape recording(tape);
        clone = Clone(points, GetStream());
    }

    tape.Backward({{*clone, seed}});
    tape.Backward({{*clone, seed}});

    EXPECT_EQ(
        Array<double>(points.GetGrad()->View(dtype_for<double>).Flatten()).List(GetStream()),
        (std::vector<double>{2.0, 4.0, 6.0, 8.0, 10.0, 12.0})
    );
}

TEST_F(MODULE_tape, crosses_streams_in_order)
{
    const Stream other(GetDevice());
    const Array<float> values = Track({1.0f, -2.0f, 3.0f}, GetStream());
    const Array<float> squares = Track({0.0f, 0.0f, 0.0f}, GetStream());
    const Array<float> loss = Track({0.0f}, GetStream());
    Tape tape;
    {
        const ScopedTape recording(tape);
        LaunchPair("Square", values, squares, other);
        GetStream().WaitStream(other);
        LaunchPair("Sum", squares, loss, GetStream());
    }

    tape.Backward(loss);
    EXPECT_EQ(ListGrad(values, GetStream()), (std::vector<float>{2.0f, -4.0f, 6.0f}));

    tape.Zero();
    EXPECT_EQ(ListGrad(values, other), (std::vector<float>{0.0f, 0.0f, 0.0f}));
}

TEST_F(MODULE_tape, crosses_devices)
{
    for (const Device& device : GetDevices())
    {
        const Stream there = device.GetStream();
        const Array<float> values = Track({1.0f, -2.0f, 3.0f}, GetStream());
        const Array<float> loss = Track({0.0f}, there);
        Tape tape;
        {
            const ScopedTape recording(tape);
            SumSquares(Array<float>(static_cast<const AnyArray&>(values).To(there)), loss, there);
        }

        tape.Backward(loss);

        EXPECT_EQ(ListGrad(values, GetStream()), (std::vector<float>{2.0f, -4.0f, 6.0f}))
            << device.GetAlias();
    }
}

TEST_F(MODULE_tape, runs_recorded_functions_in_reverse_order)
{
    std::vector<int> calls;
    Tape tape;
    tape.RecordFunc([&] { calls.push_back(1); }, {}, GetStream());
    tape.RecordFunc([&] { calls.push_back(2); }, {}, GetStream());

    tape.Backward(std::vector<TapeSeed>{});

    EXPECT_EQ(calls, (std::vector<int>{2, 1}));
}

TEST_F(MODULE_tape, refuses_launches_that_would_lose_a_gradient)
{
    const Array<float> values = Track({1.0f}, GetStream());
    const AnyArray& array = values;
    const KernelArgument pointer = KernelArgument::PointTo(array);
    const auto clear = [&](const KernelArgument& argument) {
        return [&, argument] { Launch(GetKernel("Clear"), {1, 1, 1}, {argument}, GetStream()); };
    };

    EXPECT_EQ(
        CatchWhileRecording(clear(pointer)),
        "A tape cannot record Clear, mark it [Differentiable] or give value an argument without a "
        "gradient"
    );
    EXPECT_EQ(
        CatchWhileRecording([&] { LaunchPair("ReadPlain", array, array, GetStream()); }),
        "Parameter values of ReadPlain takes ArrayView<float32, 1> and would lose the gradient of "
        "its array, declare it GradArrayView or detach the array"
    );
    EXPECT_EQ(CatchWhileRecording(clear(KernelArgument::PointTo(array.Detach()))), "");
    EXPECT_EQ(CatchArgumentError(clear(pointer)), "");
}

TEST_F(MODULE_tape, refuses_operations_it_cannot_play_backwards)
{
    const Array<float> values = Track({1.0f, 2.0f}, GetStream());
    const IndexedArray picked(values, {Array<int32_t>({1}, GetStream())}, GetStream());
    const Array<float> sums = Zeros<float>({2}, GetStream());
    const auto scan = [&](const AnyArray& scanned) {
        return [&, scanned] { utils::ArrayScan(scanned, sums, GetStream()); };
    };

    EXPECT_NE(CatchWhileRecording(scan(values)), "");
    EXPECT_NE(CatchWhileRecording([&] { picked.Contiguous(GetStream()); }), "");
    EXPECT_EQ(CatchWhileRecording(scan(values.Detach())), "");
    EXPECT_EQ(CatchWhileRecording([&] { picked.Detach().Contiguous(GetStream()); }), "");
}

TEST_F(MODULE_tape, refuses_graphs_but_follows_branches_that_run_directly)
{
    const Array<float> values = Track({3.0f}, GetStream());
    const Array<float> loss = Track({0.0f}, GetStream());
    const Array<int32_t> condition({1}, GetStream());
    const CaptureCondition is_true = {condition.GetBuffer()};
    const auto run = [&] { SumSquares(values, loss, GetStream()); };
    ScopedCapture capture(GetStream());
    const Graph graph = capture.End();

    Tape tape;
    {
        const ScopedTape recording(tape);
        EXPECT_THROW(CaptureLaunch(graph, GetStream()), ArgumentError);
        {
            const ScopedCapture nested(GetStream());
            EXPECT_THROW(CaptureIf(is_true, run, {}, GetStream()), ArgumentError);
            EXPECT_THROW(CaptureWhile(is_true, run, 1, GetStream()), ArgumentError);
        }
        CaptureIf(is_true, run, {}, GetStream());
    }
    tape.Backward(loss);

    EXPECT_EQ(ListGrad(values, GetStream()), std::vector<float>{6.0f});
    EXPECT_NO_THROW(CaptureLaunch(graph, GetStream()));
}

TEST_F(MODULE_tape, explains_wrong_uses)
{
    const Array<float> pair = Track({1.0f, 2.0f}, GetStream());
    const Array<float> plain({1.0f}, GetStream());
    Tape tape;

    EXPECT_EQ(
        CatchArgumentError([&] { tape.Backward(pair); }),
        "A loss is one float32 or float64, not 2 elements of float32"
    );
    EXPECT_EQ(
        CatchArgumentError([&] { tape.Backward(plain); }),
        "The loss has no gradient, create it with one"
    );
    EXPECT_THROW(tape.Backward({{pair, plain}}), ArgumentError);
    EXPECT_THROW(tape.Backward({{plain, plain}}), ArgumentError);
    EXPECT_EQ(
        CatchWhileRecording([] {
            Tape second;
            const ScopedTape recording(second);
        }),
        "Another tape is already recording on this thread"
    );
    EXPECT_NE(CatchWhileRecording([&] { tape.Zero(); }), "");
}

TEST_F(MODULE_tape, refuses_structures_changed_after_the_launch)
{
    const Stream stream = GetStream();
    const Array<Vec3> points(
        std::vector<Vec3>{{0.0f, 0.0f, 0.0f}, {1.0f, 0.0f, 0.0f}, {0.0f, 1.0f, 0.0f}}, stream
    );
    const Array<int32_t> indices(std::vector<int32_t>{0, 1, 2}, stream);

    Mesh mesh(points, indices, stream);
    ExpectOverwriteError(mesh, [&] { mesh.Refit(stream); }, stream);
    ExpectOverwriteError(mesh, [&] { mesh.SetPoints(Clone(points, stream), stream); }, stream);
    ExpectOverwriteError(mesh, [&] { mesh.SetVelocities(points, stream); }, stream);

    Heightfield heightfield(Zeros<float, 3>({1, 3, 3}, stream), {1.0f, 1.0f}, stream);
    ExpectOverwriteError(heightfield, [&] { heightfield.Refit(stream); }, stream);

    Bvh bvh(points, points, stream);
    ExpectOverwriteError(bvh, [&] { bvh.Refit(stream); }, stream);
    ExpectOverwriteError(bvh, [&] { bvh.Rebuild(stream); }, stream);

    HashGrid grid({4, 4, 4}, stream);
    ExpectOverwriteError(grid, [&] { grid.Build(points, 1.0f, stream); }, stream);

    const VolumeTileCapacity one_tile = {1, 1, 1};
    Volume volume =
        Volume::AllocateByTiles(points, VolumeTransform{}, std::nullopt, stream, one_tile);
    ExpectOverwriteError(volume, [&] { volume.Rebuild(points, stream); }, stream);
}

TEST_F(MODULE_tape, watches_a_structure_type_defined_outside_the_library)
{
    const Stream stream = GetDevice().GetStream();
    PointSet points(Zeros<Vec3>({2}, stream));

    ExpectOverwriteError(points, [&] { points.MarkChanged(); }, stream);
}
