# SPDX-License-Identifier: BSD-3-Clause
import pytest

import chrono_compute as cc

MEASURE_GROUND = """
#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/spatial/heightfield/Heightfield.slang"

[shader("compute")]
[numthreads(1, 1, 1)]
void MeasureGround(uniform uint64_t heightfield, uniform int grid, uniform ArrayView<float> found)
{
    MeshQueryRay hit = HeightfieldQueryRay(heightfield, grid, Vec3(0.2, 0.1, 10.0), Vec3(0.0, 0.0, -1.0), 100.0);
    found[0] = hit.result ? 10.0 - hit.t : -1.0;
}
"""


@pytest.fixture(scope="module")
def measure_ground() -> cc.Kernel:
    return cc.Module(MEASURE_GROUND).get_kernel("MeasureGround")


def measure(kernel: cc.Kernel, heightfield: cc.Heightfield, grid: int) -> float:
    found = cc.zeros(1, dtype=cc.float32, device=heightfield.device)
    cc.launch(kernel, 1, inputs=[heightfield.id, grid, found])
    height: float = found.list()[0]
    return height


def make_levels(device: cc.Device, *levels: float) -> cc.array:
    heights = [[[level] * 5] * 4 for level in levels]
    return cc.array(heights, dtype=cc.float32, device=device)


def test_describes_its_grids(device: cc.Device) -> None:
    heights = make_levels(device, 0, 1)

    heightfield = cc.Heightfield(heights, spacing=(0.5, 0.25), border=1)

    assert heightfield.id != 0
    assert heightfield.heights.ptr == heights.ptr
    assert heightfield.spacing == (0.5, 0.25)
    assert heightfield.border == 1
    assert heightfield.hardware_casting == cc.HeightfieldCasting.MARCH
    assert heightfield.revision == 0


def test_refits_listed_grids_every_grid_and_assigned_heights(
    measure_ground: cc.Kernel, device: cc.Device
) -> None:
    heightfield = cc.Heightfield(make_levels(device, 1, 2), spacing=(1, 1))

    built = [measure(measure_ground, heightfield, grid) for grid in range(2)]
    cc.copy(heightfield.heights, make_levels(device, 3, 4))
    heightfield.refit(grids=cc.array([1], dtype=cc.int32, device=device))
    listed = measure(measure_ground, heightfield, 1)
    heightfield.refit()
    refitted = measure(measure_ground, heightfield, 0)
    heightfield.heights = make_levels(device, 5, 6)

    assert built == pytest.approx([1, 2])
    assert listed == pytest.approx(4)
    assert refitted == pytest.approx(3)
    assert measure(measure_ground, heightfield, 1) == pytest.approx(6)
    assert heightfield.revision == 3


def test_sets_and_refits_regions(measure_ground: cc.Kernel, device: cc.Device) -> None:
    heightfield = cc.Heightfield(make_levels(device, 1, 1), spacing=(1, 1))
    region = cc.HeightfieldRegion(grid=1, first_row=1, first_column=2, row_count=2, column_count=2)
    patch = cc.full((2, 2), 5, dtype=cc.float32, device=device)

    heightfield.set_region(region, patch)
    raised = [measure(measure_ground, heightfield, grid) for grid in range(2)]
    revisions = [heightfield.get_grid_revision(grid) for grid in range(2)]
    cc.copy(heightfield.heights, make_levels(device, 7, 7))
    heightfield.refit_region(region)
    listed = cc.array([region], dtype=cc.HeightfieldRegion, device=device)
    heightfield.refit_regions(listed, most_rows=2, most_columns=2)

    assert raised == pytest.approx([1, 5])
    assert revisions == [0, 1]
    assert measure(measure_ground, heightfield, 1) == pytest.approx(7)
    assert heightfield.revision == 3


def test_rejects_grids_without_cells_and_mismatched_heights(device: cc.Device) -> None:
    heightfield = cc.Heightfield(make_levels(device, 1), spacing=(1, 1))

    with pytest.raises(cc.ArgumentError):
        cc.Heightfield(make_levels(device, 1), spacing=(1, 1), border=2)
    with pytest.raises(cc.ArgumentError):
        cc.Heightfield(make_levels(device, 1)[0], spacing=(1, 1))
    with pytest.raises(cc.ArgumentError):
        heightfield.heights = make_levels(device, 1, 2)


TRACK_GROUND = """
#include "chrono_compute/spatial/heightfield/Heightfield.slang"

[Differentiable]
[shader("compute")]
[numthreads(1, 1, 1)]
void TrackGround(uniform uint64_t heightfield, uniform GradArrayView<float> distance)
{
    distance[0] = HeightfieldQueryRay(heightfield, 0, Vec3(0.0, 0.0, 10.0), Vec3(0.0, 0.0, -1.0), 100.0).t;
}
"""


def test_differentiates_hits_by_the_heights(device: cc.Device) -> None:
    kernel = cc.Module(TRACK_GROUND).get_kernel("TrackGround")
    heights = cc.zeros((1, 3, 3), device=device, requires_grad=True)
    distance = cc.zeros(1, device=device, requires_grad=True)

    with cc.Tape() as tape:
        cc.launch(kernel, 1, inputs=[cc.Heightfield(heights, spacing=(1, 1)), distance])
    tape.backward(distance)

    assert heights.grad is not None
    assert heights.grad.numpy()[0].tolist() == [[0, 0, 0], [0, -1, 0], [0, 0, 0]]
