// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/runtime/types/Matrix.h"
#include "chrono_compute/runtime/types/Transform.h"

[shader("compute")]
[numthreads(1, 1, 1)]
void ApplyTransforms(uniform Transform pose,
                     uniform ArrayView<Transform> poses,
                     uniform Vec3 point,
                     uniform ArrayView<Vec3> results)
{
    results[0] = TransformPoint(pose, point);
    results[1] = TransformVector(pose, point);
    results[2] = TransformPoint(TransformInverse(pose), results[0]);
    results[3] = TransformPoint(pose * poses[0], point);
    results[4] = TransformPoint(TransformIdentity(), point);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void ApplyDoubleTransforms(uniform ArrayView<Transformd> poses, uniform ArrayView<Vec3d> points)
{
    points[0] = TransformPoint(poses[0], points[0]);
    points[1] = TransformPoint(TransformInverse(poses[0]) * poses[0], points[1]);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void ConvertTransformToMatrix(uniform Transform pose, uniform ArrayView<Mat44> matrices)
{
    matrices[0] = TransformToMatrix(pose);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void RebuildTransform(uniform Transform pose, uniform ArrayView<Transform> rebuilt)
{
    rebuilt[0] = TransformFromMatrix(TransformToMatrix(pose));
}

[shader("compute")]
[numthreads(1, 1, 1)]
void ConvertTransforms(uniform ArrayView<Transform> poses, uniform ArrayView<Transformd> converted)
{
    converted[0] = Transformd(poses[0]);
    poses[1] = Transform(converted[0]);
}
