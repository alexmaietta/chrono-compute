# SPDX-License-Identifier: BSD-3-Clause
import pytest

import chrono_compute as cc

QUERY_DISTANCES = """
#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/spatial/mesh/Mesh.slang"

[shader("compute")]
[numthreads(1, 1, 1)]
void QueryDistance(uniform uint64_t mesh, uniform Vec3 point, uniform ArrayView<float> found)
{
    MeshQueryPoint query = MeshQueryPointNoSign(mesh, point, 100.0);
    found[0] = query.result ? length(MeshEvalPosition(mesh, query.face, query.u, query.v) - point)
                            : -1.0;
    found[1] = MeshEvalVelocity(mesh, query.face, query.u, query.v).x;
}
"""

MEASURE_DISTANCE = """
#include "chrono_compute/spatial/mesh/Mesh.slang"

[Differentiable]
[shader("compute")]
[numthreads(1, 1, 1)]
void MeasureDistance(uniform uint64_t mesh,
                     uniform GradArrayView<Vec3> point,
                     uniform GradArrayView<float> distance)
{
    MeshQueryPoint query = MeshQueryPointNoSign(mesh, point[0], 100.0f);
    distance[0] = length(MeshEvalPosition(mesh, query.face, query.u, query.v) - point[0]);
}
"""

CORNERS = [[0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1]]
FACES = [0, 2, 1, 0, 1, 3, 0, 3, 2, 1, 2, 3]


@pytest.fixture(scope="module")
def query_distance() -> cc.Kernel:
    return cc.Module(QUERY_DISTANCES).get_kernel("QueryDistance")


def make_tetrahedron(device: cc.Device, **options: object) -> cc.Mesh:
    points = cc.array(CORNERS, dtype=cc.vec3, device=device)
    indices = cc.array(FACES, dtype=cc.int32, device=device)
    return cc.Mesh(points, indices, **options)  # type: ignore[arg-type]


def measure(kernel: cc.Kernel, mesh: cc.Mesh, point: tuple[float, float, float]) -> list[float]:
    found = cc.zeros(2, dtype=cc.float32, device=mesh.device)
    cc.launch(kernel, 1, inputs=[mesh.id, point, found])
    return found.list()


def test_takes_warp_constructor_options(device: cc.Device) -> None:
    velocities = cc.ones(4, dtype=cc.vec3, device=device)
    groups = cc.array([0, 0, 1, 1], dtype=cc.int32, device=device)

    mesh = make_tetrahedron(
        device,
        velocities=velocities,
        support_winding_number=True,
        bvh_constructor="SAH",
        bvh_leaf_size=2,
        groups=groups,
    )

    assert mesh.id != 0
    assert mesh.support_winding_number
    assert mesh.indices.list() == FACES
    assert mesh.velocities is not None and mesh.velocities.ptr == velocities.ptr
    assert mesh.groups is not None and mesh.groups.ptr == groups.ptr
    assert make_tetrahedron(device).velocities is None


def test_refits_when_points_are_assigned(query_distance: cc.Kernel, device: cc.Device) -> None:
    mesh = make_tetrahedron(device)
    revision = mesh.revision

    mesh.points = cc.array([[x + 5, y, z] for x, y, z in CORNERS], dtype=cc.vec3, device=device)
    assigned = measure(query_distance, mesh, (5, 0, -1))
    mesh.points.assign(CORNERS)
    mesh.refit()

    assert assigned[0] == pytest.approx(1.0)
    assert measure(query_distance, mesh, (5, 0, -1))[0] > 4.0
    assert mesh.revision == revision + 2


def test_refits_meshes_in_one_batch(query_distance: cc.Kernel, device: cc.Device) -> None:
    meshes = [make_tetrahedron(device), make_tetrahedron(device)]
    for offset, mesh in enumerate(meshes, start=5):
        mesh.points.assign([[x + offset, y, z] for x, y, z in CORNERS])

    cc.refit_meshes(meshes)

    for offset, mesh in enumerate(meshes, start=5):
        assert measure(query_distance, mesh, (offset, 0, -1))[0] == pytest.approx(1.0)
        assert mesh.revision == 1
    with pytest.raises(cc.ArgumentError):
        cc.refit_meshes([meshes[0], meshes[0]])


def test_sets_and_refits_point_ranges(query_distance: cc.Kernel, device: cc.Device) -> None:
    mesh = make_tetrahedron(device, support_point_ranges=True)
    revision = mesh.revision

    shifted = [[x + 5, y, z] for x, y, z in CORNERS[:3]]
    mesh.set_point_range(0, cc.array(shifted, dtype=cc.vec3, device=device))
    mesh.set_point_range(3, cc.array([[5, 0, 1]], dtype=cc.vec3, device=device))
    moved = measure(query_distance, mesh, (5, 0, -1))
    mesh.points.assign(CORNERS)
    mesh.refit_point_range(0, len(CORNERS))

    assert mesh.support_point_ranges
    assert moved[0] == pytest.approx(1.0)
    assert measure(query_distance, mesh, (5, 0, -1))[0] > 4.0
    assert mesh.revision == revision + 3
    with pytest.raises(cc.ArgumentError):
        make_tetrahedron(device).refit_point_range(0, 1)


def test_rebuilds_and_takes_new_topology(query_distance: cc.Kernel, device: cc.Device) -> None:
    mesh = make_tetrahedron(device)
    mesh_id = mesh.id

    mesh.points.assign([[x + 5, y, z] for x, y, z in CORNERS])
    mesh.rebuild(bvh_constructor="SAH")
    mesh.rebuild()
    assert mesh.bvh_constructor == cc.BvhConstructor.SAH
    rebuilt = measure(query_distance, mesh, (5, 0, -1))
    triangle = cc.array([[0, 0, 0], [1, 0, 0], [0, 1, 0]], dtype=cc.vec3, device=device)
    mesh.set_topology(
        triangle,
        cc.array([0, 1, 2], dtype=cc.int32, device=device),
        velocities=cc.full(3, (3, 0, 0), dtype=cc.vec3, device=device),
        groups=cc.zeros(1, dtype=cc.int32, device=device),
    )
    replaced = measure(query_distance, mesh, (0.2, 0.2, -2))

    assert rebuilt[0] == pytest.approx(1.0)
    assert replaced == pytest.approx([2.0, 3.0])
    assert mesh.id == mesh_id
    assert (mesh.revision, mesh.topology_revision) == (3, 3)
    assert mesh.points.ptr == triangle.ptr
    with pytest.raises(cc.ArgumentError):
        mesh.set_topology(triangle[:2], mesh.indices)


def test_reads_assigned_velocities(query_distance: cc.Kernel, device: cc.Device) -> None:
    mesh = make_tetrahedron(device)

    before = measure(query_distance, mesh, (0.2, 0.2, -1))
    mesh.velocities = cc.full(4, (3, 0, 0), dtype=cc.vec3, device=device)

    assert before[1] == 0.0
    assert measure(query_distance, mesh, (0.2, 0.2, -1))[1] == pytest.approx(3.0)


def test_builds_meshes_on_slices_of_one_shared_column(
    query_distance: cc.Kernel, device: cc.Device
) -> None:
    triangle = [[0, 0, 0], [1, 0, 0], [0, 1, 0]]
    apart = [[x + 5, y, z] for x, y, z in triangle]
    column = cc.array(triangle + apart, dtype=cc.vec3, device=device)
    indices = cc.array([0, 1, 2], dtype=cc.int32, device=device)
    first = cc.Mesh(column[0:3], indices)
    second = cc.Mesh(column[3:6], indices)

    before = measure(query_distance, second, (5.25, 0.25, 1.0))[0]
    cc.copy(
        column,
        cc.array(triangle + [[x, y, z + 1] for x, y, z in apart], dtype=cc.vec3, device=device),
    )
    second.refit()

    assert before == pytest.approx(1.0)
    assert measure(query_distance, second, (5.25, 0.25, 1.0))[0] == pytest.approx(0.0, abs=1e-6)
    assert measure(query_distance, first, (0.25, 0.25, 1.0))[0] == pytest.approx(1.0)


def test_rejects_wrong_sizes_and_unknown_constructors(device: cc.Device) -> None:
    mesh = make_tetrahedron(device)
    points = cc.zeros(3, dtype=cc.vec3, device=device)

    with pytest.raises(cc.ArgumentError):
        mesh.points = points
    with pytest.raises(cc.ArgumentError):
        make_tetrahedron(device, groups=cc.zeros(3, dtype=cc.int32, device=device))
    with pytest.raises(cc.ArgumentError, match="cubql"):
        make_tetrahedron(device, bvh_constructor="cubql")


def test_differentiates_queries_by_the_point_and_the_mesh(device: cc.Device) -> None:
    kernel = cc.Module(MEASURE_DISTANCE).get_kernel("MeasureDistance")
    corners = cc.array(CORNERS, dtype=cc.vec3, device=device, requires_grad=True)
    indices = cc.array(FACES, dtype=cc.int32, device=device)
    point = cc.array([[3.0, 0.0, 0.0]], dtype=cc.vec3, device=device, requires_grad=True)
    distance = cc.zeros(1, device=device, requires_grad=True)

    with cc.Tape() as tape:
        cc.launch(kernel, 1, inputs=[cc.Mesh(corners, indices), point, distance])
    tape.backward(distance)

    assert point.grad is not None and corners.grad is not None
    assert point.grad.numpy().tolist() == [[1.0, 0.0, 0.0]]
    assert corners.grad.numpy().tolist() == [[0, 0, 0], [-1, 0, 0], [0, 0, 0], [0, 0, 0]]


def test_refuses_gradients_through_a_refitted_mesh(device: cc.Device) -> None:
    kernel = cc.Module(MEASURE_DISTANCE).get_kernel("MeasureDistance")
    mesh = make_tetrahedron(device)
    point = cc.array([[3.0, 0.0, 0.0]], dtype=cc.vec3, device=device, requires_grad=True)
    distance = cc.zeros(1, device=device, requires_grad=True)

    with cc.Tape() as tape:
        cc.launch(kernel, 1, inputs=[mesh, point, distance])
    mesh.refit()

    with pytest.raises(cc.OverwriteError, match="mesh of MeasureDistance"):
        tape.backward(distance)


def test_drops_refit_data_and_takes_short_indices(
    query_distance: cc.Kernel, device: cc.Device
) -> None:
    points = cc.array(CORNERS, dtype=cc.vec3, device=device)
    indices = cc.array(FACES, dtype=cc.uint16, device=device)

    mesh = cc.Mesh(points, indices, support_refit=False)

    assert not mesh.support_refit
    assert make_tetrahedron(device).support_refit
    assert mesh.indices.dtype == cc.uint16
    assert measure(query_distance, mesh, (0, 0, -1))[0] == pytest.approx(1.0)
    with pytest.raises(cc.ArgumentError, match="support_refit"):
        mesh.refit()


def test_updates_some_groups(device: cc.Device) -> None:
    groups = cc.array([0, 0, 1, 1], dtype=cc.int32, device=device)
    mesh = make_tetrahedron(device, groups=groups, group_count=2)
    mask = cc.array([True, False], dtype=cc.bool, device=device)
    revision = mesh.revision
    topology_revision = mesh.topology_revision

    mesh.refit_groups(mask)
    mesh.rebuild_groups(mask)

    assert mesh.revision == revision + 2
    assert mesh.topology_revision == topology_revision + 1


def test_measures_growth(device: cc.Device) -> None:
    groups = cc.array([0, 0, 1, 1], dtype=cc.int32, device=device)
    mesh = make_tetrahedron(device, groups=groups, group_count=2, track_growth=True)
    growth = cc.zeros(2, dtype=cc.float32, device=device)

    mesh.measure_growth(growth)

    assert mesh.track_growth
    assert mesh.group_count == 2
    assert mesh.group_roots is not None
    assert growth.list() == [1.0, 1.0]

    points = cc.array(CORNERS, dtype=cc.vec3, device=device)
    indices = cc.array(FACES, dtype=cc.int32, device=device)
    one_group = cc.zeros(4, dtype=cc.int32, device=device)
    mesh.set_topology(points, indices, groups=one_group, group_count=1)
    assert mesh.group_count == 1


def test_names_both_types_when_an_array_does_not_match(device: cc.Device) -> None:
    points = cc.zeros(3, dtype=cc.vec3, device=device)
    indices = cc.array([0, 1, 2], dtype=cc.int32, device=device)
    message = "Expected a 1D vec3 array, not a 1D int32 array"

    with pytest.raises(cc.ArgumentError, match=message):
        cc.Mesh(indices, indices)
    with pytest.raises(cc.ArgumentError, match=message):
        cc.Mesh(points, indices, velocities=indices)
