// SPDX-License-Identifier: BSD-3-Clause

#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/array/tape/Tape.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/module/Map.h"
#include "support/DeviceTest.h"

using namespace chrono_compute;

namespace {

using MODULE_map = DeviceTest;

const MapFunction blend = {
    "Blend",
    "[Differentiable] float Blend(float a, float b, float t) { return a * b + t; }"
};

}  // namespace

TEST_F(MODULE_map, broadcasts_arrays_and_constants)
{
    const Array<float, 2> column(AnyArray(Array<float>({1.0f, 2.0f}, GetStream())).Reshape({2, 1}));
    const Array<float> row({10.0f, 20.0f, 30.0f}, GetStream());

    const AnyArray mapped = Map(blend, {column, row, 1.0f}, GetStream());

    EXPECT_EQ(mapped.GetShape(), (std::vector<int32_t>{2, 3}));
    EXPECT_EQ(
        (Array<float, 2>(mapped).List(GetStream())),
        (std::vector<float>{11.0f, 21.0f, 31.0f, 21.0f, 41.0f, 61.0f})
    );
}

TEST_F(MODULE_map, infers_the_element_type_of_the_result)
{
    const Array<Vec3> vectors({{1.0f, 2.0f, 3.0f}, {4.0f, 5.0f, 6.0f}}, GetStream());

    const AnyArray sums =
        Map({"CountPositive", "int CountPositive(Vec3 v) { return int(v.x > 2) + int(v.y > 2); }"},
            {vectors},
            GetStream());

    EXPECT_EQ(Array<int32_t>(sums).List(GetStream()), (std::vector<int32_t>{0, 2}));
}

TEST_F(MODULE_map, writes_in_place)
{
    const Array<float> values({-1.0f, 0.25f, 3.0f}, GetStream());

    Map({"clamp"}, {values, 0.0f, 1.0f}, values, GetStream());

    EXPECT_EQ(values.List(GetStream()), (std::vector<float>{0.0f, 0.25f, 1.0f}));
}

TEST_F(MODULE_map, maps_more_elements_than_one_row_of_groups)
{
    constexpr int32_t count = 65535 * 256 + 3;
    const Array<uint8_t> bytes = Zeros<uint8_t>({count}, GetStream());

    Map({"Advance", "uint8_t Advance(uint8_t v) { return uint8_t(v + 1); }"},
        {bytes},
        bytes,
        GetStream());

    const std::vector<uint8_t> listed = bytes.List(GetStream());
    EXPECT_EQ(listed.front(), 1);
    EXPECT_EQ(listed.back(), 1);
}

TEST_F(MODULE_map, sums_gradients_over_broadcast_elements)
{
    const AnyArray scale = Array<float>({2.0f}, GetStream()).WithGrad(GetStream());
    const AnyArray row = Array<float>({10.0f, 20.0f, 30.0f}, GetStream()).WithGrad(GetStream());

    Tape tape;
    const AnyArray mapped = [&] {
        const ScopedTape recording(tape);
        return Map(blend, {scale, row, 1.0f}, GetStream());
    }();
    ASSERT_TRUE(mapped.RequiresGrad());
    tape.Backward({{mapped, OnesLike(mapped, GetStream())}});

    EXPECT_EQ(Array<float>(*scale.GetGrad()).List(GetStream()), (std::vector<float>{60.0f}));
    EXPECT_EQ(
        Array<float>(*row.GetGrad()).List(GetStream()), (std::vector<float>{2.0f, 2.0f, 2.0f})
    );
}

TEST_F(MODULE_map, refuses_inputs_it_cannot_map)
{
    const Array<float> two = Zeros<float>({2}, GetStream());
    const Array<float> three = Zeros<float>({3}, GetStream());

    EXPECT_THROW(Map(blend, {two, three, 1.0f}, GetStream()), ArgumentError);
    EXPECT_THROW(Map(blend, {1.0f, 2.0f, 3.0f}, GetStream()), ArgumentError);
    EXPECT_THROW(Map(blend, {two}, GetStream()), ArgumentError);
    EXPECT_THROW(Map({"Missing"}, {two}, GetStream()), ArgumentError);
}
