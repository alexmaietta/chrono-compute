// SPDX-License-Identifier: BSD-3-Clause

#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "chrono_compute/runtime/types/Matrix.h"
#include "support/DeviceTest.h"
#include "utest_TYPES_matrix_kernels.h"

using namespace chrono_compute;

namespace {

using TYPES_matrix = DeviceTest;

void ExpectVector(const Vec3& actual, const Vec3& expected)
{
    EXPECT_EQ(actual.x, expected.x);
    EXPECT_EQ(actual.y, expected.y);
    EXPECT_EQ(actual.z, expected.z);
}

}  // namespace

TEST_F(TYPES_matrix, multiplies_row_major_matrices_from_parameters_and_arrays)
{
    const Mat33 matrix = {{{1.0f, 2.0f, 3.0f}, {4.0f, 5.0f, 6.0f}, {7.0f, 8.0f, 9.0f}}};
    const Array<Mat33> stored(std::vector<Mat33>{matrix}, GetStream());
    const Array<Vec3> results = Zeros<Vec3>({3}, GetStream());

    Launch(
        types_test::MultiplyMatrices,
        {1, 1, 1},
        {matrix, stored, {1.0f, 2.0f, 3.0f}, results},
        GetStream()
    );
    const std::vector<Vec3> values = results.List(GetStream());

    ExpectVector(values[0], {14.0f, 32.0f, 50.0f});
    ExpectVector(values[1], {14.0f, 32.0f, 50.0f});
    ExpectVector(values[2], matrix.rows[1]);
}

TEST_F(TYPES_matrix, multiplies_spatial_matrices_longer_than_slang_vectors)
{
    constexpr int spatial_length = 6;
    SpatialMatrix matrix = {};
    SpatialVector ones = {};
    for (int row = 0; row < spatial_length; ++row)
    {
        ones.components[row] = 1.0f;
        for (int column = 0; column < spatial_length; ++column)
            matrix.rows[row].components[column] = static_cast<float>(row * spatial_length + column);
    }
    const Array<SpatialMatrix> matrices(std::vector<SpatialMatrix>{matrix}, GetStream());
    const Array<SpatialVector> vectors(std::vector<SpatialVector>{ones}, GetStream());
    const Array<SpatialVector> results = Zeros<SpatialVector>({1}, GetStream());

    Launch(types_test::MultiplySpatial, {1, 1, 1}, {matrices, vectors, results}, GetStream());
    const SpatialVector product = results.List(GetStream())[0];

    for (int row = 0; row < spatial_length; ++row)
    {
        float row_sum = 0.0f;
        for (const float component : matrix.rows[row].components)
            row_sum += component;
        EXPECT_EQ(product.components[row], row_sum);
    }
}
