// SPDX-License-Identifier: BSD-3-Clause

#include <cstddef>
#include <cstdint>
#include <random>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Capture.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/module/Launch.h"
#include "chrono_compute/runtime/module/Module.h"
#include "support/DeviceTest.h"

using namespace chrono_compute;

namespace {

class MODULE_determinism : public DeviceTest {
  private:
    ScopedDeviceConfig m_config = {GetDevice(), {Determinism::RunToRun}};
};

constexpr const char* source = R"slang(
#include "chrono_compute/runtime/array/GradArrayView.h"
#include "chrono_compute/runtime/atomics/Atomics.slang"

[shader("compute")]
[numthreads(64, 1, 1)]
void Accumulate<T : IAtomicElement>(uniform ArrayView<T> values,
                                    uniform ArrayView<T> sums,
                                    uint3 thread: SV_DispatchThreadID)
{
    int i = int(thread.x);
    if (i < Length(values))
        AtomicAdd(sums, i % Length(sums), values[i]);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void Exchange(uniform ArrayView<Vec3> forces, uniform ArrayView<Vec3> sums, uint3 thread: SV_DispatchThreadID)
{
    int i = int(thread.x);
    if (i >= Length(forces))
        return;

    AtomicAdd(sums, 0, forces[i]);
    AtomicSub(sums, 1, forces[i]);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void AddManyTimes(uniform ArrayView<float> sums, uniform int count)
{
    for (int i = 0; i < count; ++i)
        AtomicAdd(sums, 0, 1.0f);
}

[shader("compute")]
[numthreads(64, 1, 1)]
void Count(uniform ArrayView<int> counts, uint3 thread: SV_DispatchThreadID)
{
    AtomicAdd(counts, 0, 1);
}

[Differentiable]
[shader("compute")]
[numthreads(64, 1, 1)]
void Scale(uniform GradArrayView<float> table,
           uniform GradArrayView<float> values,
           uniform GradArrayView<float> results,
           uint3 thread: SV_DispatchThreadID)
{
    int i = int(thread.x);
    if (i < Length(values))
        results[i] = table[i % Length(table)] * values[i];
}

[Differentiable]
[shader("compute")]
[numthreads(64, 1, 1)]
void SquareTwice(uniform GradArrayView<float> values,
                 uniform GradArrayView<float> squares,
                 uniform GradArrayView<float> results,
                 uint3 thread: SV_DispatchThreadID)
{
    int i = int(thread.x);
    if (i >= Length(values))
        return;

    squares[i] = values[i] * values[i];
    results[i] = squares[i] * squares[i];
}
)slang";

const Module& GetModule()
{
    static const Module module(source);
    return module;
}

template <typename T>
std::vector<T> DrawValues(int32_t count)
{
    std::mt19937 generator(3);
    std::uniform_real_distribution<T> distribution(T(-1), T(1));

    std::vector<T> values;
    for (int32_t item = 0; item < count; ++item)
        values.push_back(distribution(generator));
    return values;
}

constexpr int32_t value_count = 20000;
constexpr int32_t sum_count = 3;

template <typename T>
std::vector<T> Accumulate(const std::vector<T>& values, const Stream& stream)
{
    const Array<T> sums = Zeros<T>({sum_count}, stream);
    Launch(
        GetModule().GetKernel("Accumulate"),
        {value_count, 1, 1},
        {Array<T>(values, stream), sums},
        stream
    );
    return sums.List(stream);
}

template <typename T>
void ExpectRepeatedSums(T tolerance, const Stream& stream)
{
    const std::vector<T> values = DrawValues<T>(value_count);
    std::vector<double> expected(sum_count);
    for (size_t item = 0; item < values.size(); ++item)
        expected[item % sum_count] += double{values[item]};

    const std::vector<T> sums = Accumulate(values, stream);

    EXPECT_EQ(Accumulate(values, stream), sums);
    for (size_t index = 0; index < expected.size(); ++index)
        EXPECT_NEAR(sums[index], expected[index], tolerance) << "sum " << index;
}

std::vector<float> DifferentiateScale(const Stream& stream)
{
    const Array<float> table = Ones<float>({sum_count}, stream).WithGrad(stream);
    const Array<float> values =
        Array<float>(DrawValues<float>(value_count), stream).WithGrad(stream);
    const Array<float> results =
        Zeros<float>({value_count}, stream).WithGrad(Ones<float>({value_count}, stream));
    Launch(
        GetModule().GetKernel("Scale").GetBackward(),
        {value_count, 1, 1},
        {table, values, results},
        stream
    );
    return table.GetGrad()->List(stream);
}

}  // namespace

TEST_F(MODULE_determinism, repeats_float_sums_bit_for_bit)
{
    ExpectRepeatedSums<float>(1e-3f, GetStream());
}

TEST_F(MODULE_determinism, repeats_double_sums_bit_for_bit)
{
    ExpectRepeatedSums<double>(1e-11, GetStream());
}

TEST_F(MODULE_determinism, sums_the_same_values_in_any_order_to_the_same_bits)
{
    const std::vector<float> values = DrawValues<float>(value_count - value_count % sum_count);
    std::vector<float> shifted(values.begin() + sum_count, values.end());
    shifted.insert(shifted.end(), values.begin(), values.begin() + sum_count);

    EXPECT_EQ(Accumulate(shifted, GetStream()), Accumulate(values, GetStream()));
}

TEST_F(MODULE_determinism, adds_and_subtracts_vectors)
{
    const Array<Vec3> forces({{1.0f, 2.0f, 3.0f}, {4.0f, 5.0f, 6.0f}}, GetStream());
    const Array<Vec3> sums = Zeros<Vec3>({2}, GetStream());

    Launch(GetModule().GetKernel("Exchange"), {2, 1, 1}, {forces, sums}, GetStream());

    const std::vector<Vec3> found = sums.List(GetStream());
    EXPECT_EQ(found[0].x, 5.0f);
    EXPECT_EQ(found[0].z, 9.0f);
    EXPECT_EQ(found[1].x, -5.0f);
    EXPECT_EQ(found[1].z, -9.0f);
}

TEST_F(MODULE_determinism, repeats_gradients_of_shared_elements_bit_for_bit)
{
    const std::vector<float> gradient = DifferentiateScale(GetStream());

    EXPECT_EQ(DifferentiateScale(GetStream()), gradient);
}

TEST_F(MODULE_determinism, differentiates_through_elements_a_kernel_reads_back)
{
    const Array<float> values = Array<float>({2.0f, 3.0f}, GetStream()).WithGrad(GetStream());
    const Array<float> squares = Zeros<float>({2}, GetStream()).WithGrad(GetStream());
    const Array<float> results =
        Zeros<float>({2}, GetStream()).WithGrad(Ones<float>({2}, GetStream()));
    const Kernel square = GetModule().GetKernel("SquareTwice");

    Launch(square, {2, 1, 1}, {values, squares, results}, GetStream());
    Launch(square.GetBackward(), {2, 1, 1}, {values, squares, results}, GetStream());

    EXPECT_EQ(values.GetGrad()->List(GetStream()), (std::vector<float>{32.0f, 108.0f}));
    EXPECT_EQ(squares.GetGrad()->List(GetStream()), (std::vector<float>{0.0f, 0.0f}));
}

TEST_F(MODULE_determinism, replays_from_a_graph_as_it_runs_eagerly)
{
    const std::vector<float> values = DrawValues<float>(value_count);
    const std::vector<float> expected = Accumulate(values, GetStream());
    const Array<float> value_array(values, GetStream());
    Array<float> sums = Zeros<float>({sum_count}, GetStream());

    ScopedCapture capture(GetStream());
    sums.Fill(0.0f, GetStream());
    Launch(
        GetModule().GetKernel("Accumulate"), {value_count, 1, 1}, {value_array, sums}, GetStream()
    );
    const Graph graph = capture.End();

    CaptureLaunch(graph, GetStream());
    EXPECT_EQ(sums.List(GetStream()), expected);
    CaptureLaunch(graph, GetStream());
    EXPECT_EQ(sums.List(GetStream()), expected);
}

TEST_F(MODULE_determinism, reports_how_many_records_a_kernel_needs)
{
    Array<float> sums = Zeros<float>({1}, GetStream());
    const Kernel add = GetModule().GetKernel("AddManyTimes");

    std::string message;
    try
    {
        Launch(add, {1, 1, 1}, {sums, 20}, GetStream());
        GetStream().Synchronize();
    }
    catch (const ArgumentError& error)
    {
        message = error.what();
    }
    EXPECT_NE(message.find("AddManyTimes"), std::string::npos) << message;
    EXPECT_NE(message.find("at least 20"), std::string::npos) << message;

    GetDevice().SetConfig({Determinism::RunToRun, 20});
    sums.Fill(0.0f, GetStream());
    Launch(add, {1, 1, 1}, {sums, 20}, GetStream());
    EXPECT_EQ(sums.List(GetStream()), std::vector<float>{20.0f});
}

TEST_F(MODULE_determinism, leaves_integer_sums_to_the_kernel)
{
    const Array<int32_t> counts = Zeros<int32_t>({1}, GetStream());

    Launch(GetModule().GetKernel("Count"), {128, 1, 1}, {counts}, GetStream());

    EXPECT_EQ(counts.List(GetStream()), std::vector<int32_t>{128});
}

TEST_F(MODULE_determinism, refuses_a_config_without_room_for_records)
{
    EXPECT_THROW(GetDevice().SetConfig({Determinism::RunToRun, 0}), ArgumentError);
}
