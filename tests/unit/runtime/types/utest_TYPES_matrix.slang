// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/runtime/types/Matrix.h"

[shader("compute")]
[numthreads(1, 1, 1)]
void MultiplyMatrices(uniform Mat33 matrix,
                      uniform ArrayView<Mat33> stored,
                      uniform Vec3 vector,
                      uniform ArrayView<Vec3> results)
{
    results[0] = mul(matrix, vector);
    results[1] = mul(stored[0], vector);
    results[2] = stored[0][1];
}

[shader("compute")]
[numthreads(1, 1, 1)]
void MultiplySpatial(uniform ArrayView<SpatialMatrix> matrices,
                     uniform ArrayView<SpatialVector> vectors,
                     uniform ArrayView<SpatialVector> results)
{
    const int spatial_length = 6;
    SpatialMatrix matrix = matrices[0];
    SpatialVector vector = vectors[0];

    SpatialVector product = {};
    for (int row = 0; row < spatial_length; ++row)
    {
        float sum = 0.0;
        for (int column = 0; column < spatial_length; ++column)
            sum += matrix[row, column] * vector[column];
        product[row] = sum;
    }
    results[0] = product;
}
