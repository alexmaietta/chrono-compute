# SPDX-License-Identifier: BSD-3-Clause
import chrono_compute_test_extension as extension

import chrono_compute as cc

READ_POINT = """
#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/runtime/types/Vector.h"

[shader("compute")]
[numthreads(1, 1, 1)]
void ReadPoint(uniform uint64_t points, uniform ArrayView<Vec3> result)
{
    result[0] = DevicePointer<Vec3>(points)[1];
}
"""


class NamedPoints:
    def __init__(self, points: extension.PointSet) -> None:
        self.points = points

    def __spatial_structure__(self) -> cc.SpatialStructure:
        return self.points.__spatial_structure__()


def read_point(
    points: extension.PointSet | NamedPoints | cc.SpatialStructure, device: cc.Device
) -> list[float]:
    result = cc.zeros(1, dtype=cc.vec3, device=device)
    cc.launch(cc.Module(READ_POINT).get_kernel("ReadPoint"), 1, inputs=[points, result])
    point: list[float] = result.numpy()[0].tolist()
    return point


def test_kernels_take_structures_from_other_modules(device: cc.Device) -> None:
    array = cc.array([[1, 2, 3], [4, 5, 6]], dtype=cc.vec3, device=device)
    points = extension.PointSet(array)

    assert read_point(points, device) == [4, 5, 6]
    assert read_point(NamedPoints(points), device) == [4, 5, 6]
    assert read_point(points.__spatial_structure__(), device) == [4, 5, 6]


def test_structures_list_their_contents(device: cc.Device) -> None:
    array = cc.zeros(2, dtype=cc.vec3, device=device)

    structure = extension.PointSet(array).__spatial_structure__()

    assert structure.id == array.ptr
    assert structure.device == device
    assert [held.ptr for held in structure.list_contents().arrays] == [array.ptr]
