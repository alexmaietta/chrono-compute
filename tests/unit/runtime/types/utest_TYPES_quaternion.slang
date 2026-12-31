// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/runtime/types/Matrix.h"
#include "chrono_compute/runtime/types/Quaternion.h"

[shader("compute")]
[numthreads(1, 1, 1)]
void RotateVectors(uniform Quat rotation,
                   uniform ArrayView<Quat> rotations,
                   uniform Vec3 vector,
                   uniform ArrayView<Vec3> results)
{
    results[0] = QuatRotate(rotation, vector);
    results[1] = QuatRotateInverse(rotation, results[0]);
    results[2] = QuatRotate(rotation * rotations[0], vector);
    results[3] = QuatRotate(QuatIdentity(), vector);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void BuildRotation(uniform Vec3 axis, uniform float angle, uniform ArrayView<Quat> result)
{
    result[0] = QuatFromAxisAngle(axis, angle);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void ConvertToMatrix(uniform Quat rotation, uniform ArrayView<Vec3> rows)
{
    Mat33 rotation_matrix = QuatToMatrix(rotation);
    for (int row = 0; row < 3; ++row)
        rows[row] = rotation_matrix[row];
}

[shader("compute")]
[numthreads(1, 1, 1)]
void ConvertFromMatrix(uniform ArrayView<Quat> rotations, uniform ArrayView<Quat> results, uint3 thread: SV_DispatchThreadID)
{
    int row = int(thread.x);
    results[row] = QuatFromMatrix(QuatToMatrix(rotations[row]));
}

[shader("compute")]
[numthreads(1, 1, 1)]
void ConvertRollPitchYaw(uniform ArrayView<Vec3> angles,
                         uniform ArrayView<Quat> rotations,
                         uniform ArrayView<Vec3> recovered,
                         uniform ArrayView<Quat> rebuilt,
                         uint3 thread: SV_DispatchThreadID)
{
    int row = int(thread.x);
    rotations[row] = QuatFromRpy(angles[row]);
    recovered[row] = QuatToRpy(rotations[row]);
    rebuilt[row] = QuatFromRpy(recovered[row]);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void InterpolateRotations(uniform Quat start,
                          uniform Quat end,
                          uniform ArrayView<float> times,
                          uniform ArrayView<Quat> results,
                          uint3 thread: SV_DispatchThreadID)
{
    int row = int(thread.x);
    results[row] = QuatSlerp(start, end, times[row]);
}

[shader("compute")]
[numthreads(1, 1, 1)]
void ReadAxisAndAngle(uniform Quat rotation, uniform ArrayView<Vec4> result)
{
    AxisAngle<float> turn = QuatToAxisAngle(rotation);
    result[0] = Vec4(turn.axis, turn.angle);
}
