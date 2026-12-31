// SPDX-License-Identifier: BSD-3-Clause

#include <algorithm>
#include <array>
#include <cstdint>
#include <numeric>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "chrono_compute/runtime/types/Matrix.h"
#include "chrono_compute/runtime/types/Transform.h"
#include "support/DeviceTest.h"
#include "utest_ATOMICS_atomics_kernels.h"

using namespace chrono_compute;

namespace {

using ATOMICS_atomics = DeviceTest;

constexpr int32_t thread_count = 96;
constexpr std::array<uint32_t, 3> dim = {thread_count, 1, 1};

std::vector<int32_t> CountUp(int32_t count)
{
    std::vector<int32_t> values(static_cast<size_t>(count));
    std::iota(values.begin(), values.end(), 0);
    return values;
}

}  // namespace

TEST_F(ATOMICS_atomics, update_integers_and_return_the_old_values)
{
    const Stream stream = GetStream();
    const Array<int32_t> ints(std::vector<int32_t>{0, 0, 0, -1}, stream);
    const Array<uint32_t> bits(std::vector<uint32_t>{0u, ~0u, 0u}, stream);
    const Array<int64_t> longs(std::vector<int64_t>{0, 0}, stream);
    const Array<uint64_t> wide_bits = Zeros<uint64_t>({1}, stream);
    const Array<int32_t> olds = Zeros<int32_t>({thread_count}, stream);

    Launch(
        atomics_test::UpdateIntegers,
        dim,
        {ints, bits, longs, wide_bits, olds, thread_count},
        stream
    );

    std::vector<int32_t> sorted_olds = olds.List(stream);
    std::sort(sorted_olds.begin(), sorted_olds.end());
    EXPECT_EQ(sorted_olds, CountUp(thread_count));
    EXPECT_EQ(
        ints.List(stream),
        (std::vector<int32_t>{thread_count, -2 * thread_count, -100, thread_count - 1})
    );
    EXPECT_EQ(bits.List(stream), (std::vector<uint32_t>{~0u, 0u, ~0u}));
    EXPECT_EQ(
        longs.List(stream),
        (std::vector<int64_t>{int64_t{thread_count} << 33, -(int64_t{thread_count - 1} << 40)})
    );
    EXPECT_EQ(wide_bits.List(stream), (std::vector<uint64_t>{~((uint64_t{1} << 32) - 1)}));
}

TEST_F(ATOMICS_atomics, update_floats_and_doubles_exactly)
{
    const Stream stream = GetStream();
    const Array<float> floats(std::vector<float>{0.0f, 0.0f, 0.0f, -1.0f}, stream);
    const Array<double> doubles(std::vector<double>{0.0, 0.0, 0.0, -1.0}, stream);

    Launch(atomics_test::UpdateFloats, dim, {floats, doubles, thread_count}, stream);

    EXPECT_EQ(
        floats.List(stream),
        (std::vector<float>{
            0.5f * thread_count, -0.25f * thread_count, -10.5f, 2.0f * (thread_count - 1)
        })
    );
    EXPECT_EQ(
        doubles.List(stream),
        (std::vector<double>{
            0.25 * thread_count, -0.5 * thread_count, -3.25, 4.0 * (thread_count - 1)
        })
    );
}

TEST_F(ATOMICS_atomics, compare_and_exchange_hand_each_value_to_one_thread)
{
    const Stream stream = GetStream();
    const Array<int32_t> counter = Zeros<int32_t>({1}, stream);
    const Array<float> float_counter = Zeros<float>({1}, stream);
    const Array<int32_t> slot = Zeros<int32_t>({1}, stream);
    const Array<int32_t> taken = Zeros<int32_t>({thread_count}, stream);

    Launch(
        atomics_test::ExchangeValues,
        dim,
        {counter, float_counter, slot, taken, thread_count},
        stream
    );

    std::vector<int32_t> seen = taken.List(stream);
    seen.push_back(slot.List(stream)[0]);
    std::sort(seen.begin(), seen.end());
    EXPECT_EQ(counter.List(stream)[0], thread_count);
    EXPECT_EQ(float_counter.List(stream)[0], static_cast<float>(thread_count));
    EXPECT_EQ(seen, CountUp(thread_count + 1));
}

TEST_F(ATOMICS_atomics, update_composites_one_component_at_a_time)
{
    const Stream stream = GetStream();
    const Array<Vec3, 2> vectors = Zeros<Vec3, 2>({2, 3}, stream);
    const Array<Vec2i, 3> int_vectors = Zeros<Vec2i, 3>({1, 2, 2}, stream);
    const Array<Mat33> matrices = Zeros<Mat33>({1}, stream);
    const Array<Quat> rotations = Zeros<Quat>({1}, stream);
    const Array<Transform, 4> poses = Zeros<Transform, 4>({1, 2, 1, 2}, stream);
    const Array<Vec3> first_vectors = Zeros<Vec3>({thread_count}, stream);

    Launch(
        atomics_test::UpdateComposites,
        dim,
        {vectors, int_vectors, matrices, rotations, poses, first_vectors, thread_count},
        stream
    );

    const float count = thread_count;
    const Vec3 vector_sum = vectors.List(stream)[5];
    EXPECT_EQ(vector_sum.x, count);
    EXPECT_EQ(vector_sum.y, 2.0f * count);
    EXPECT_EQ(vector_sum.z, 4.0f * count);

    std::vector<float> first_x;
    for (const Vec3& first : first_vectors.List(stream))
        first_x.push_back(first.x);
    std::sort(first_x.begin(), first_x.end());
    EXPECT_EQ(first_x.front(), 0.0f);
    EXPECT_EQ(first_x.back(), count - 1.0f);

    const Vec2i int_maximum = int_vectors.List(stream)[3];
    EXPECT_EQ(int_maximum.x, thread_count - 1);
    EXPECT_EQ(int_maximum.y, 0);

    const Mat33 matrix_sum = matrices.List(stream)[0];
    EXPECT_EQ(matrix_sum.rows[0].y, 2.0f * count);
    EXPECT_EQ(matrix_sum.rows[2].x, 7.0f * count);

    const Quat rotation_sum = rotations.List(stream)[0];
    EXPECT_EQ(rotation_sum.x, count);
    EXPECT_EQ(rotation_sum.w, 0.5f * count);

    const Transform pose_minimum = poses.List(stream)[3];
    EXPECT_EQ(pose_minimum.p.x, 0.0f);
    EXPECT_EQ(pose_minimum.p.z, 1.0f - count);
    EXPECT_EQ(pose_minimum.q.w, 0.0f);
}
