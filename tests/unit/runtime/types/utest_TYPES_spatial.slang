// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/runtime/types/Spatial.h"

[shader("compute")]
[numthreads(1, 1, 1)]
void CombineSpatialVectors(uniform SpatialVector a, uniform SpatialVector b, uniform ArrayView<SpatialVector> results)
{
    results[0] = SpatialCross(a, b);
    results[1] = SpatialCrossDual(a, b);
    results[2] = 2.0 * a - b + (-a);
    results[3] = MakeSpatialVector(SpatialBottom(a), SpatialTop(a));
}

[shader("compute")]
[numthreads(1, 1, 1)]
void MoveSpatialVectors(uniform Transform pose,
                        uniform SpatialVector twist,
                        uniform SpatialVector wrench,
                        uniform ArrayView<SpatialVector> results,
                        uniform ArrayView<float> powers)
{
    Mat33 rotation = QuatToMatrix(pose.q);
    Mat33 lever = Mat33(cross(pose.p, rotation._m00_m10_m20),
                        cross(pose.p, rotation._m01_m11_m21),
                        cross(pose.p, rotation._m02_m12_m22));
    results[0] = TransformTwist(pose, twist);
    results[1] = SpatialAdjoint(rotation, transpose(lever)) * twist;
    powers[0] = SpatialDot(twist, wrench);
    powers[1] = SpatialDot(results[0], TransformWrench(pose, wrench));
}
