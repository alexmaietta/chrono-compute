// SPDX-License-Identifier: BSD-3-Clause

#include <cmath>
#include <limits>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "chrono_compute/runtime/types/Scalar.h"
#include "support/DeviceTest.h"
#include "utest_TYPES_scalar_kernels.h"

using namespace chrono_compute;

namespace {

using TYPES_scalar = DeviceTest;

float RoundTrip(float value)
{
    return static_cast<float>(Half(value));
}

}  // namespace

TEST_F(TYPES_scalar, keeps_values_that_half_precision_holds_exactly)
{
    const float smallest_normal = std::ldexp(1.0f, -14);
    const float smallest_subnormal = std::ldexp(1.0f, -24);
    const float largest = 65504.0f;

    for (const float value : {0.0f, -2.0f, 1.5f, largest, smallest_normal, smallest_subnormal})
        EXPECT_EQ(RoundTrip(value), value);
    EXPECT_EQ(Half(1.0f).bits, 0x3c00);
}

TEST_F(TYPES_scalar, rounds_to_the_nearest_even_half)
{
    const float half_step_above_one = std::ldexp(1.0f, -11);

    EXPECT_EQ(RoundTrip(1.0f + half_step_above_one), 1.0f);
    EXPECT_EQ(RoundTrip(1.0f + 3 * half_step_above_one), 1.0f + std::ldexp(1.0f, -9));
    EXPECT_EQ(RoundTrip(std::ldexp(1.0f, -25)), 0.0f);
    EXPECT_EQ(RoundTrip(std::ldexp(1.5f, -25)), std::ldexp(1.0f, -24));
}

TEST_F(TYPES_scalar, overflows_to_infinity_and_keeps_nan)
{
    const float infinity = std::numeric_limits<float>::infinity();

    EXPECT_EQ(RoundTrip(65520.0f), infinity);
    EXPECT_EQ(RoundTrip(-1.0e6f), -infinity);
    EXPECT_TRUE(std::isnan(RoundTrip(std::numeric_limits<float>::quiet_NaN())));
}

TEST_F(TYPES_scalar, rounds_bfloat16_to_the_nearest_even_value_on_the_host_and_the_device)
{
    const float infinity = std::numeric_limits<float>::infinity();
    const float half_step_above_one = std::ldexp(1.0f, -8);
    const float smallest_subnormal = std::ldexp(1.0f, -133);
    const std::vector<float> values = {
        -2.5f,
        1.0f + half_step_above_one,
        1.0f + 3 * half_step_above_one,
        std::numeric_limits<float>::max(),
        -infinity,
        smallest_subnormal
    };
    const std::vector<float> expected = {-2.5f,    1.0f,      1.0f + 4 * half_step_above_one,
                                         infinity, -infinity, smallest_subnormal};
    const int32_t count = static_cast<int32_t>(values.size());
    const Array<BFloat16> rounded = Zeros<BFloat16>({count}, GetStream());
    const Array<float> scaled = Zeros<float>({count}, GetStream());

    Launch(
        types_test::RoundAndScale, {static_cast<uint32_t>(count), 1, 1},
        {Array<float>(values, GetStream()), BFloat16(2.0f), rounded, scaled}, GetStream()
    );
    const std::vector<BFloat16> on_device = rounded.List(GetStream());

    EXPECT_EQ(BFloat16(1.0f).bits, 0x3f80);
    EXPECT_EQ(scaled.List(GetStream())[0], -5.0f);
    for (size_t index = 0; index < values.size(); ++index)
    {
        EXPECT_EQ(static_cast<float>(BFloat16(values[index])), expected[index]);
        EXPECT_EQ(on_device[index].bits, BFloat16(values[index]).bits);
    }
}

TEST_F(TYPES_scalar, keeps_nan_when_bfloat16_drops_its_payload)
{
    const float nan_in_dropped_bits = std::nextafter(
        std::numeric_limits<float>::infinity(), std::numeric_limits<float>::quiet_NaN()
    );
    const Array<BFloat16> rounded = Zeros<BFloat16>({1}, GetStream());
    const Array<float> scaled = Zeros<float>({1}, GetStream());
    const Array<float> values(std::vector<float>{nan_in_dropped_bits}, GetStream());

    Launch(
        types_test::RoundAndScale, {1, 1, 1}, {values, BFloat16(1.0f), rounded, scaled}, GetStream()
    );

    EXPECT_TRUE(std::isnan(static_cast<float>(BFloat16(nan_in_dropped_bits))));
    EXPECT_TRUE(std::isnan(static_cast<float>(rounded.List(GetStream())[0])));
}

TEST_F(TYPES_scalar, stores_bools_in_a_byte_and_halves_in_two_on_the_device)
{
    const Array<Bool> flags(std::vector<Bool>{true, false, true}, GetStream());
    const Array<Half> values(std::vector<Half>{1.5f, -2.0f, 0.25f}, GetStream());

    Launch(types_test::FlipAndScale, {3, 1, 1}, {flags, values, Half(2.0f)}, GetStream());
    const std::vector<Bool> flipped = flags.List(GetStream());
    const std::vector<Half> scaled = values.List(GetStream());

    EXPECT_EQ(sizeof(Bool), 1);
    EXPECT_EQ(
        std::vector<bool>(flipped.begin(), flipped.end()), (std::vector<bool>{false, true, false})
    );
    EXPECT_EQ(static_cast<float>(scaled[0]), 3.0f);
    EXPECT_EQ(static_cast<float>(scaled[1]), -4.0f);
    EXPECT_EQ(static_cast<float>(scaled[2]), 0.5f);
}
