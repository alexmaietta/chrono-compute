// SPDX-License-Identifier: BSD-3-Clause

#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Capture.h"
#include "chrono_compute/runtime/utils/Cast.h"
#include "support/DeviceTest.h"

using namespace chrono_compute;

using UTILS_cast = DeviceTest;

TEST_F(UTILS_cast, converts_floats_to_integers_by_truncation)
{
    const Array<float> source(std::vector<float>{1.9f, -2.7f, 300.5f}, GetStream());
    const Array<int32_t> integers = Zeros<int32_t>({3}, GetStream());
    const Array<uint8_t> bytes = Zeros<uint8_t>({3}, GetStream());

    utils::ArrayCast(source, integers, GetStream());
    utils::ArrayCast(integers, bytes, GetStream());

    EXPECT_EQ(integers.List(GetStream()), (std::vector<int32_t>{1, -2, 300}));
    EXPECT_EQ(bytes.List(GetStream()), (std::vector<uint8_t>{1, 254, 44}));
}

TEST_F(UTILS_cast, converts_between_bools_halves_and_unsigned_integers)
{
    const Array<uint64_t> source(std::vector<uint64_t>{0, 3, 0xffffffffffffffffull}, GetStream());
    const Array<Bool> flags = Zeros<Bool>({3}, GetStream());
    const Array<Half> halves = Zeros<Half>({3}, GetStream());

    utils::ArrayCast(source, flags, GetStream());
    utils::ArrayCast(flags, halves, GetStream());
    const std::vector<Bool> listed = flags.List(GetStream());
    const std::vector<Half> converted = halves.List(GetStream());

    EXPECT_EQ(
        std::vector<bool>(listed.begin(), listed.end()), (std::vector<bool>{false, true, true})
    );
    EXPECT_EQ(static_cast<float>(converted[0]), 0.0f);
    EXPECT_EQ(static_cast<float>(converted[2]), 1.0f);
}

TEST_F(UTILS_cast, converts_bfloat16_through_floats_doubles_and_integers)
{
    const Array<double> source(std::vector<double>{1.5, -300.0}, GetStream());
    const Array<BFloat16> weights = Zeros<BFloat16>({2}, GetStream());
    const Array<float> floats = Zeros<float>({2}, GetStream());
    const Array<int32_t> integers = Zeros<int32_t>({2}, GetStream());

    utils::ArrayCast(source, weights, GetStream());
    utils::ArrayCast(weights, floats, GetStream());
    utils::ArrayCast(weights, integers, GetStream());

    EXPECT_EQ(weights.List(GetStream())[0].bits, BFloat16(1.5f).bits);
    EXPECT_EQ(floats.List(GetStream()), (std::vector<float>{1.5f, -300.0f}));
    EXPECT_EQ(integers.List(GetStream()), (std::vector<int32_t>{1, -300}));
}

TEST_F(UTILS_cast, converts_each_component_of_matching_vectors)
{
    const Array<Vec3> source(
        std::vector<Vec3>{{1.5f, 2.5f, 3.5f}, {-1.0f, 0.0f, 1.0f}}, GetStream()
    );
    const Array<Vec3d> target = Zeros<Vec3d>({2}, GetStream());

    utils::ArrayCast(source, target, GetStream());
    const std::vector<Vec3d> values = target.List(GetStream());

    EXPECT_EQ(values[0].z, 3.5);
    EXPECT_EQ(values[1].x, -1.0);
}

TEST_F(UTILS_cast, converts_wide_integers_to_floats_and_keeps_doubles_exact)
{
    constexpr int64_t beyond_float = (int64_t{1} << 40) + 1;
    const Array<int64_t> source(std::vector<int64_t>{-3, beyond_float}, GetStream());
    const Array<float> floats = Zeros<float>({2}, GetStream());
    const Array<double> doubles = Zeros<double>({2}, GetStream());

    utils::ArrayCast(source, floats, GetStream());
    utils::ArrayCast(source, doubles, GetStream());

    EXPECT_EQ(
        floats.List(GetStream()), (std::vector<float>{-3.0f, static_cast<float>(beyond_float)})
    );
    EXPECT_EQ(
        doubles.List(GetStream()), (std::vector<double>{-3.0, static_cast<double>(beyond_float)})
    );
}

TEST_F(UTILS_cast, flattens_mismatched_element_shapes_to_scalars)
{
    const Array<Vec2> source(std::vector<Vec2>{{1.0f, 2.0f}, {3.0f, 4.0f}}, GetStream());
    const Array<int16_t> target = Zeros<int16_t>({4}, GetStream());

    utils::ArrayCast(source, target, GetStream(), 1);

    EXPECT_EQ(target.List(GetStream()), (std::vector<int16_t>{1, 2, 0, 0}));
}

TEST_F(UTILS_cast, reads_strided_and_reversed_sources)
{
    const Array<int32_t> source(std::vector<int32_t>{1, 2, 3, 4}, GetStream());
    const AnyArray reversed =
        static_cast<const AnyArray&>(source)[{ArraySlice{std::nullopt, std::nullopt, -2}}];
    const Array<double> target = Zeros<double>({2}, GetStream());

    utils::ArrayCast(reversed, target, GetStream());

    EXPECT_EQ(target.List(GetStream()), (std::vector<double>{4.0, 2.0}));
}

TEST_F(UTILS_cast, replays_a_captured_cast_like_an_eager_one)
{
    const Stream stream(GetDevice());
    Array<float> source(std::vector<float>{1.5f, 2.5f}, stream);
    const Array<int32_t> eager = Zeros<int32_t>({2}, stream);
    const Array<int32_t> replayed = Zeros<int32_t>({2}, stream);

    CaptureBegin(stream);
    utils::ArrayCast(source, replayed, stream);
    const Graph graph = CaptureEnd(stream);

    source.Assign({7.5f, -8.5f}, stream);
    utils::ArrayCast(source, eager, stream);
    CaptureLaunch(graph, stream);

    EXPECT_EQ(replayed.List(stream), eager.List(stream));
}

TEST_F(UTILS_cast, rejects_mismatched_shapes_structs_and_partial_multidimensional_casts)
{
    const Array<float> three = Zeros<float>({3}, GetStream());
    const Array<int32_t> two = Zeros<int32_t>({2}, GetStream());
    const Array<int32_t, 2> grid = Zeros<int32_t, 2>({2, 2}, GetStream());
    const Array<float, 2> other_grid = Zeros<float, 2>({2, 2}, GetStream());

    EXPECT_THROW(utils::ArrayCast(three, two, GetStream()), ArgumentError);
    EXPECT_THROW(utils::ArrayCast(three, two, GetStream(), 3), ArgumentError);
    EXPECT_THROW(utils::ArrayCast(grid, other_grid, GetStream(), 1), ArgumentError);
}
