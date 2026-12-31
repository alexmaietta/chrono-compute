// SPDX-License-Identifier: BSD-3-Clause

#include <cstddef>
#include <cstdint>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Capture.h"
#include "chrono_compute/runtime/utils/Scatter.h"
#include "support/DeviceTest.h"

using namespace chrono_compute;

namespace {

class UTILS_scatter : public DeviceTest, public ::testing::WithParamInterface<Determinism> {
  private:
    ScopedDeviceConfig m_config = {GetDevice(), {GetParam()}};
};

class UTILS_scatter_in_order : public DeviceTest {
  private:
    ScopedDeviceConfig m_config = {GetDevice(), {Determinism::RunToRun}};
};

using UTILS_scatter_arrays = DeviceTest;

struct Contributions {
    std::vector<float> values;
    std::vector<int32_t> indices;
};

Contributions DrawContributions(int32_t count, int32_t target_count)
{
    std::mt19937 generator(7);
    std::uniform_real_distribution<float> values(-1.0f, 1.0f);
    std::uniform_int_distribution<int32_t> indices(0, target_count - 1);

    Contributions drawn;
    for (int32_t item = 0; item < count; ++item)
    {
        drawn.values.push_back(values(generator));
        drawn.indices.push_back(indices(generator));
    }
    return drawn;
}

std::vector<float> Scatter(
    const Contributions& contributions,
    int32_t target_count,
    const Stream& stream
)
{
    const Array<float> out = Zeros<float>({target_count}, stream);
    utils::ScatterAdd(
        Array<float>(contributions.values, stream),
        Array<int32_t>(contributions.indices, stream),
        out,
        stream
    );
    return out.List(stream);
}

}  // namespace

INSTANTIATE_TEST_SUITE_P(
    modes,
    UTILS_scatter,
    ::testing::Values(Determinism::NotGuaranteed, Determinism::RunToRun),
    [](const ::testing::TestParamInfo<Determinism>& mode) {
        return mode.param == Determinism::RunToRun ? "run_to_run" : "not_guaranteed";
    }
);

TEST_P(UTILS_scatter, adds_to_what_the_targets_hold)
{
    const Array<float> out({10.0f, 20.0f, 30.0f}, GetStream());

    utils::ScatterAdd(
        Array<float>({1.0f, 2.0f, 4.0f}, GetStream()),
        Array<int32_t>({2, 0, 2}, GetStream()),
        out,
        GetStream()
    );

    EXPECT_EQ(out.List(GetStream()), (std::vector<float>{12.0f, 20.0f, 35.0f}));
}

TEST_P(UTILS_scatter, sums_every_value_that_shares_a_target)
{
    constexpr int32_t item_count = 20000;
    const Contributions ones = {
        std::vector<float>(item_count, 1.0f), std::vector<int32_t>(item_count, 1)
    };

    EXPECT_EQ(Scatter(ones, 2, GetStream()), (std::vector<float>{0.0f, float{item_count}}));
}

TEST_P(UTILS_scatter, skips_indices_outside_the_targets)
{
    const Array<float> out = Zeros<float>({2}, GetStream());

    utils::ScatterAdd(
        Array<float>({1.0f, 2.0f, 4.0f}, GetStream()),
        Array<int32_t>({-1, 1, 2}, GetStream()),
        out,
        GetStream()
    );

    EXPECT_EQ(out.List(GetStream()), (std::vector<float>{0.0f, 2.0f}));
}

TEST_F(UTILS_scatter_in_order, repeats_long_sums_bit_for_bit)
{
    constexpr int32_t target_count = 3;
    const Contributions contributions = DrawContributions(20000, target_count);
    std::vector<double> expected(target_count);
    for (size_t item = 0; item < contributions.values.size(); ++item)
        expected[static_cast<size_t>(contributions.indices[item])] +=
            double{contributions.values[item]};

    const std::vector<float> sums = Scatter(contributions, target_count, GetStream());

    EXPECT_EQ(Scatter(contributions, target_count, GetStream()), sums);
    for (size_t target = 0; target < expected.size(); ++target)
        EXPECT_NEAR(sums[target], expected[target], 1e-3) << "target " << target;
}

TEST_P(UTILS_scatter, adds_vectors_through_strided_arrays)
{
    const Array<Vec3> values(
        {{1.0f, 2.0f, 3.0f}, {9.0f, 9.0f, 9.0f}, {4.0f, 5.0f, 6.0f}, {9.0f, 9.0f, 9.0f}},
        GetStream()
    );
    const Array<Vec3> out = Zeros<Vec3>({2}, GetStream());

    utils::ScatterAdd(
        values[ArraySlice{0, 4, 2}], Array<int32_t>({1, 1}, GetStream()), out, GetStream()
    );

    const std::vector<Vec3> sums = out.List(GetStream());
    EXPECT_EQ(sums[0].x, 0.0f);
    EXPECT_EQ(sums[1].x, 5.0f);
    EXPECT_EQ(sums[1].y, 7.0f);
    EXPECT_EQ(sums[1].z, 9.0f);
}

TEST_P(UTILS_scatter, keeps_the_precision_of_doubles)
{
    const Array<double> out = Zeros<double>({1}, GetStream());

    utils::ScatterAdd(
        Array<double>({1.0, 1e-12}, GetStream()),
        Array<int32_t>({0, 0}, GetStream()),
        out,
        GetStream()
    );

    EXPECT_EQ(out.List(GetStream()), std::vector<double>{1.0 + 1e-12});
}

TEST_P(UTILS_scatter, replays_from_a_graph_as_it_runs_eagerly)
{
    const Array<float> values({1.0f, 2.0f, 4.0f}, GetStream());
    const Array<int32_t> indices({1, 0, 1}, GetStream());
    const Array<float> out = Zeros<float>({2}, GetStream());

    ScopedCapture capture(GetStream());
    utils::ScatterAdd(values, indices, out, GetStream());
    const Graph graph = capture.End();
    CaptureLaunch(graph, GetStream());
    CaptureLaunch(graph, GetStream());

    EXPECT_EQ(out.List(GetStream()), (std::vector<float>{4.0f, 10.0f}));
}

TEST_F(UTILS_scatter_arrays, refuses_arrays_that_do_not_match)
{
    const Array<float> values = Zeros<float>({2}, GetStream());
    const Array<int32_t> indices = Zeros<int32_t>({2}, GetStream());
    const Array<int32_t> too_few = Zeros<int32_t>({1}, GetStream());

    EXPECT_THROW(utils::ScatterAdd(indices, indices, indices, GetStream()), ArgumentError);
    EXPECT_THROW(utils::ScatterAdd(values, too_few, values, GetStream()), ArgumentError);
    EXPECT_THROW(
        utils::ScatterAdd(values, indices, Zeros<double>({2}, GetStream()), GetStream()),
        ArgumentError
    );
}
