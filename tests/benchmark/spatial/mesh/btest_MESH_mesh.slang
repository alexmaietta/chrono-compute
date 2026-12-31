// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/spatial/mesh/Mesh.slang"
#include "support/CameraRays.slang"

[shader("compute")]
[numthreads(64, 1, 1)]
void TraceMesh(uniform uint64_t mesh,
               uniform int width,
               uniform ArrayView<float> depths,
               uint3 thread: SV_DispatchThreadID)
{
    int pixel = int(thread.x);
    if (pixel >= Length(depths))
        return;

    Vec3 direction = FindCameraDirection(pixel, width);
    MeshQueryRay hit = MeshQueryRay(mesh, camera_eye, direction, camera_reach);
    depths[pixel] = hit.result ? hit.t : -1.0;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void FindClosestPoints(uniform uint64_t mesh,
                       uniform ArrayView<Vec3> probes,
                       uniform ArrayView<int> faces,
                       uint3 thread: SV_DispatchThreadID)
{
    int probe = int(thread.x);
    if (probe >= Length(faces))
        return;

    MeshQueryPoint closest = MeshQueryPointNoSign(mesh, probes[probe], camera_reach);
    faces[probe] = closest.face;
}

[shader("compute")]
[numthreads(64, 1, 1)]
void FindWindingSigns(uniform uint64_t mesh,
                      uniform ArrayView<Vec3> probes,
                      uniform ArrayView<float> signs,
                      uint3 thread: SV_DispatchThreadID)
{
    int probe = int(thread.x);
    if (probe >= Length(signs))
        return;

    MeshQueryPoint closest = MeshQueryPointSignWindingNumber(mesh, probes[probe], camera_reach);
    signs[probe] = closest.sign;
}
