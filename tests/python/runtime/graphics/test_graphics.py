# SPDX-License-Identifier: BSD-3-Clause
from collections.abc import Sequence

import pytest

import chrono_compute as cc

TRACE_DOWN = """
#include "chrono_compute/runtime/graphics/AccelerationStructures.slang"
#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/runtime/types/Vector.h"

[shader("compute")]
[numthreads(1, 1, 1)]
void TraceDown(uniform uint64_t structure, uniform Vec3 origin, uniform ArrayView<Vec4> hits)
{
    RayDesc ray;
    ray.Origin = origin;
    ray.Direction = Vec3(0.0, 0.0, -1.0);
    ray.TMin = 0.0;
    ray.TMax = 100.0;

    RayQuery<RAY_FLAG_NONE> query;
    query.TraceRayInline(FindAccelerationStructure(structure), RAY_FLAG_NONE, 0xFF, ray);
    while (query.Proceed())
    {
        if (query.CandidateType() == CANDIDATE_PROCEDURAL_PRIMITIVE)
            query.CommitProceduralPrimitiveHit(1.0);
    }

    bool is_hit = query.CommittedStatus() != COMMITTED_NOTHING;
    hits[0] = is_hit ? Vec4(query.CommittedRayT(), float(query.CommittedInstanceID()),
                            float(query.CommittedPrimitiveIndex()), 0.0)
                     : Vec4(-1.0);
}
"""

IDENTITY = [0, 0, 0, 0, 0, 0, 1]
ABOVE_ORIGIN = (0.25, 0.25, 5.0)
MISS = -1.0


@pytest.fixture(scope="module")
def device(device: cc.Device) -> cc.Device:
    if not device.supports_ray_tracing:
        pytest.skip("needs ray tracing")
    return device


@pytest.fixture(scope="module")
def trace_down() -> cc.Kernel:
    return cc.Module(TRACE_DOWN).get_kernel("TraceDown")


def make_triangle(height: float, device: cc.Device) -> cc.graphics.TriangleGeometry:
    corners = [[0, 0, height], [1, 0, height], [0, 1, height]]
    points = cc.array(corners, dtype=cc.vec3, device=device)
    indices = cc.array([0, 1, 2], dtype=cc.uint16, device=device)
    return cc.graphics.TriangleGeometry(points, indices)


def trace(
    kernel: cc.Kernel, structure: int, origin: Sequence[float], device: cc.Device
) -> list[float]:
    hits = cc.zeros(1, dtype=cc.vec4, device=device)
    cc.launch(kernel, 1, inputs=[structure, origin, hits])
    return list(hits.list()[0])


def make_inputs(
    poses: Sequence[Sequence[Sequence[float]]], device: cc.Device, **fields: cc.array
) -> cc.graphics.InstanceInputs:
    shape = (len(poses), len(poses[0]))
    return cc.graphics.InstanceInputs(
        cc.array(poses, dtype=cc.transform, device=device),
        cc.zeros(shape, dtype=cc.int32, device=device),
        cc.full(shape, 0xFF, dtype=cc.uint8, device=device),
        **fields,
    )


def place(
    bottom_levels: Sequence[cc.graphics.BottomLevelAccelerationStructure],
    inputs: cc.graphics.InstanceInputs,
    device: cc.Device,
) -> cc.graphics.InstanceAccelerationStructure:
    options = cc.graphics.AccelerationStructureOptions(allow_update=True)
    instances = cc.graphics.InstanceAccelerationStructure(
        bottom_levels, inputs.poses.shape, options, device=device
    )
    instances.rebuild(inputs)
    return instances


def test_describes_build_options() -> None:
    options = cc.graphics.AccelerationStructureOptions(cc.graphics.BuildPreference.FAST_BUILD)
    options.allow_update = True

    assert options.preference == cc.graphics.BuildPreference.FAST_BUILD
    assert options.allow_update
    assert not cc.graphics.AccelerationStructureOptions().allow_update

    bottom_level = cc.graphics.BottomLevelOptions(options, compact=True)
    bottom_level.build.allow_update = False

    assert bottom_level.compact
    assert not bottom_level.build.allow_update
    assert bottom_level.build.preference == cc.graphics.BuildPreference.FAST_BUILD


def test_traces_refitted_triangles_and_instances(trace_down: cc.Kernel, device: cc.Device) -> None:
    updatable = cc.graphics.AccelerationStructureOptions(allow_update=True)
    options = cc.graphics.BottomLevelOptions(updatable, compact=True)
    triangle = cc.graphics.BottomLevelAccelerationStructure([make_triangle(0, device)], options)
    instances = place([triangle], make_inputs([[IDENTITY]], device), device)
    assert trace(trace_down, instances.get_id(0), ABOVE_ORIGIN, device)[0] == pytest.approx(5.0)

    triangle.refit([make_triangle(2, device)])
    instances.rebuild(make_inputs([[IDENTITY]], device))
    assert trace(trace_down, instances.get_id(0), ABOVE_ORIGIN, device)[0] == pytest.approx(3.0)

    instances.refit(cc.array([[[0, 0, -1, 0, 0, 0, 1]]], dtype=cc.transform, device=device))
    assert trace(trace_down, instances.get_id(0), ABOVE_ORIGIN, device)[0] == pytest.approx(4.0)

    instances.refit(make_inputs([[[0, 0, 1, 0, 0, 0, 1]]], device))
    assert trace(trace_down, instances.get_id(0), ABOVE_ORIGIN, device)[0] == pytest.approx(2.0)


def test_rebuilds_listed_structures(trace_down: cc.Kernel, device: cc.Device) -> None:
    structure_count = 8
    triangle = cc.graphics.BottomLevelAccelerationStructure([make_triangle(0, device)])
    instances = place([triangle], make_inputs([[IDENTITY]] * structure_count, device), device)

    raised = make_inputs([[[0, 0, 1, 0, 0, 0, 1]]] * structure_count, device)
    instances.rebuild_structures(raised, [2])

    assert trace(trace_down, instances.get_id(2), ABOVE_ORIGIN, device)[0] == pytest.approx(4.0)
    assert trace(trace_down, instances.get_id(3), ABOVE_ORIGIN, device)[0] == pytest.approx(5.0)
    with pytest.raises(cc.ArgumentError):
        instances.rebuild_structures(raised, [structure_count])


def test_refits_listed_structures(trace_down: cc.Kernel, device: cc.Device) -> None:
    structure_count = 8
    triangle = cc.graphics.BottomLevelAccelerationStructure([make_triangle(0, device)])
    instances = place([triangle], make_inputs([[IDENTITY]] * structure_count, device), device)

    raised = make_inputs([[[0, 0, 1, 0, 0, 0, 1]]] * structure_count, device)
    instances.refit_structures(raised, [2])

    assert trace(trace_down, instances.get_id(2), ABOVE_ORIGIN, device)[0] == pytest.approx(4.0)
    assert trace(trace_down, instances.get_id(3), ABOVE_ORIGIN, device)[0] == pytest.approx(5.0)
    with pytest.raises(cc.ArgumentError):
        instances.refit_structures(raised, [structure_count])


def test_scales_instances_when_rebuilt_and_refitted(
    trace_down: cc.Kernel, device: cc.Device
) -> None:
    triangle = cc.graphics.BottomLevelAccelerationStructure([make_triangle(1, device)])
    doubled = cc.array([[[1, 1, 2]]], dtype=cc.vec3, device=device)
    inputs = make_inputs([[IDENTITY]], device, scales=doubled)
    instances = place([triangle], inputs, device)

    assert inputs.scales is not None
    assert trace(trace_down, instances.get_id(0), ABOVE_ORIGIN, device)[0] == pytest.approx(3.0)

    tripled = cc.array([[[1, 1, 3]]], dtype=cc.vec3, device=device)
    instances.refit(inputs.poses, scales=tripled)
    assert trace(trace_down, instances.get_id(0), ABOVE_ORIGIN, device)[0] == pytest.approx(2.0)


def test_builds_and_refits_bottom_levels_in_batches(
    trace_down: cc.Kernel, device: cc.Device
) -> None:
    updatable = cc.graphics.AccelerationStructureOptions(allow_update=True)
    batch = cc.graphics.build_bottom_levels(
        [[make_triangle(0, device)], [make_triangle(1, device)]],
        cc.graphics.BottomLevelOptions(updatable),
    )

    cc.graphics.refit_bottom_levels(batch, [[make_triangle(2, device)], [make_triangle(3, device)]])

    one_world = make_inputs([[IDENTITY]], device)
    placed = [place([bottom_level], one_world, device) for bottom_level in batch]
    distances = [trace(trace_down, each.get_id(0), ABOVE_ORIGIN, device)[0] for each in placed]
    assert distances == pytest.approx([3.0, 2.0])

    lowered = [[make_triangle(4, device)], [make_triangle(4, device)]]
    cc.graphics.rebuild_bottom_levels(batch, lowered)

    distances = [trace(trace_down, each.get_id(0), ABOVE_ORIGIN, device)[0] for each in placed]
    assert distances == pytest.approx([1.0, 1.0])


def test_rebuilds_and_clones_bottom_levels(trace_down: cc.Kernel, device: cc.Device) -> None:
    triangle = cc.graphics.BottomLevelAccelerationStructure([make_triangle(0, device)])
    clone = triangle.clone()

    triangle.rebuild([make_triangle(2, device)])

    one_world = make_inputs([[IDENTITY]], device)
    placed = [place([bottom_level], one_world, device) for bottom_level in [triangle, clone]]
    distances = [trace(trace_down, each.get_id(0), ABOVE_ORIGIN, device)[0] for each in placed]
    assert distances == pytest.approx([3.0, 5.0])

    assert clone.id != triangle.id
    assert clone.device == device
    assert clone.memory_size == triangle.memory_size


def test_replaces_a_bottom_level(trace_down: cc.Kernel, device: cc.Device) -> None:
    triangle = cc.graphics.BottomLevelAccelerationStructure([make_triangle(0, device)])
    raised = cc.graphics.BottomLevelAccelerationStructure([make_triangle(2, device)])
    one_world = make_inputs([[IDENTITY]], device)
    instances = place([triangle], one_world, device)

    instances.replace_bottom_level(0, raised)
    instances.rebuild(one_world)

    assert trace(trace_down, instances.get_id(0), ABOVE_ORIGIN, device)[0] == pytest.approx(3.0)
    with pytest.raises(cc.ArgumentError):
        instances.replace_bottom_level(1, raised)


def test_refits_only_when_built_with_allow_update(device: cc.Device) -> None:
    triangle = cc.graphics.BottomLevelAccelerationStructure([make_triangle(0, device)])

    with pytest.raises(cc.ArgumentError):
        triangle.refit([make_triangle(2, device)])


def test_offers_boxes_to_the_kernel(trace_down: cc.Kernel, device: cc.Device) -> None:
    lowers = cc.array([[0, 0, 0], [10, 0, 0]], dtype=cc.vec3, device=device)
    uppers = cc.array([[1, 1, 1], [11, 1, 1]], dtype=cc.vec3, device=device)
    boxes = cc.graphics.BottomLevelAccelerationStructure([cc.graphics.BoxGeometry(lowers, uppers)])
    instances = place([boxes], make_inputs([[IDENTITY]], device), device)

    assert trace(trace_down, instances.get_id(0), (10.5, 0.5, 5.0), device)[:3] == [1.0, 0.0, 1.0]
    assert trace(trace_down, instances.get_id(0), (5.0, 0.5, 5.0), device)[0] == MISS


def test_reports_custom_indices_and_honors_flags(trace_down: cc.Kernel, device: cc.Device) -> None:
    points = cc.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=cc.vec3, device=device)
    see_through = cc.graphics.TriangleGeometry(points, is_opaque=False)
    bottom_level = cc.graphics.BottomLevelAccelerationStructure([see_through])
    flags = [
        [cc.graphics.InstanceFlags.FORCE_OPAQUE.value],
        [cc.graphics.InstanceFlags.NONE.value],
    ]
    inputs = make_inputs(
        [[IDENTITY], [IDENTITY]],
        device,
        custom_indices=cc.array([[7], [8]], dtype=cc.int32, device=device),
        flags=cc.array(flags, dtype=cc.uint8, device=device),
    )
    instances = place([bottom_level], inputs, device)

    assert trace(trace_down, instances.get_id(0), ABOVE_ORIGIN, device)[:2] == [5.0, 7.0]
    assert trace(trace_down, instances.get_id(1), ABOVE_ORIGIN, device)[0] == MISS


def test_keeps_one_structure_per_row(device: cc.Device) -> None:
    triangle = cc.graphics.BottomLevelAccelerationStructure([make_triangle(0, device)])
    inputs = make_inputs([[IDENTITY], [IDENTITY]], device)
    instances = place([triangle], inputs, device)

    assert inputs.custom_indices is None
    assert inputs.flags is None
    assert instances.shape == (2, 1)
    assert instances.memory_size > 0
    assert instances.ids.list() == [instances.get_id(0), instances.get_id(1)]
    assert triangle.id != 0
