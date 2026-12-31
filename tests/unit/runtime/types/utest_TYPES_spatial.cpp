// SPDX-License-Identifier: BSD-3-Clause

#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "chrono_compute/runtime/types/Transform.h"
#include "chrono_compute/runtime/types/Vector.h"
#include "support/DeviceTest.h"
#include "utest_TYPES_spatial_kernels.h"

using namespace chrono_compute;

namespace {

using TYPES_spatial = DeviceTest;

void ExpectNear(const SpatialVector& actual, const SpatialVector& expected)
{
    constexpr float tolerance = 1e-5f;
    for (int i = 0; i < 6; ++i)
        EXPECT_NEAR(actual.components[i], expected.components[i], tolerance) << i;
}

}  // namespace

TEST_F(TYPES_spatial, crosses_and_combines_vectors_like_warp)
{
    const SpatialVector a = {{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}};
    const SpatialVector b = {{0.0f, 1.0f, 0.0f, 0.0f, 0.0f, 1.0f}};
    const Array<SpatialVector> results = Zeros<SpatialVector>({4}, GetStream());

    Launch(types_test::CombineSpatialVectors, {1, 1, 1}, {a, b, results}, GetStream());
    const std::vector<SpatialVector> values = results.List(GetStream());

    ExpectNear(values[0], {{-3.0f, 0.0f, 1.0f, -4.0f, -1.0f, 4.0f}});
    ExpectNear(values[1], {{2.0f, -4.0f, 1.0f, 2.0f, -1.0f, 0.0f}});
    ExpectNear(values[2], {{1.0f, 1.0f, 3.0f, 4.0f, 5.0f, 5.0f}});
    ExpectNear(values[3], {{4.0f, 5.0f, 6.0f, 1.0f, 2.0f, 3.0f}});
}

TEST_F(TYPES_spatial, moves_twists_and_wrenches_between_frames_and_keeps_their_power)
{
    const Transform pose = {{1.0f, -2.0f, 0.5f}, {0.5f, 0.5f, 0.5f, 0.5f}};
    const SpatialVector twist = {{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f}};
    const SpatialVector wrench = {{-1.0f, 0.5f, 2.0f, 3.0f, -2.0f, 1.0f}};
    const Array<SpatialVector> moved = Zeros<SpatialVector>({2}, GetStream());
    const Array<float> powers = Zeros<float>({2}, GetStream());

    Launch(
        types_test::MoveSpatialVectors, {1, 1, 1}, {pose, twist, wrench, moved, powers}, GetStream()
    );

    const std::vector<SpatialVector> twists = moved.List(GetStream());
    const std::vector<float> values = powers.List(GetStream());
    ExpectNear(twists[0], {{3.0f, 1.0f, 2.0f, 1.5f, 3.5f, 12.0f}});
    ExpectNear(twists[1], twists[0]);
    EXPECT_NEAR(values[1], values[0], 1e-4f);
}
