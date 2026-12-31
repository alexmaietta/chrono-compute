# SPDX-License-Identifier: BSD-3-Clause
import pathlib

import chrono_compute as cc
import numpy as np
import pytest

SAMPLE_FLOATS = """
#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/spatial/volume/Volume.slang"

[shader("compute")]
[numthreads(64, 1, 1)]
void SampleFloats(uniform uint64_t volume,
                  uniform ArrayView<Vec3> points,
                  uniform ArrayView<float> linear,
                  uniform ArrayView<Vec3> gradients,
                  uniform ArrayView<float> closest,
                  uint3 thread: SV_DispatchThreadID)
{
    int index = int(thread.x);
    if (index >= points.shape[0])
        return;

    Vec3 gradient;
    linear[index] = VolumeSampleGradF(volume, points[index], volume_linear, gradient);
    gradients[index] = gradient;
    closest[index] = VolumeSampleF(volume, points[index], volume_closest);
}
"""

VOXELS = [[5, 5, 5], [0, 0, 0], [100, -3, 7], [6, 5, 5]]


@pytest.fixture(scope="module")
def sample_floats() -> cc.Kernel:
    return cc.Module(SAMPLE_FLOATS).get_kernel("SampleFloats")


def sorted_rows(points: cc.array) -> list[list[int]]:
    return sorted(points.numpy().reshape(-1, 3).tolist())


def allocate_floats() -> cc.Volume:
    tiles = cc.array(VOXELS, dtype=cc.vec3i)
    return cc.Volume.allocate_by_tiles(
        tiles, voxel_size=0.5, bg_value=2.5, translation=cc.vec3(1.0, 2.0, 3.0)
    )


def join_grids_with_densities(
    first: np.ndarray, second: np.ndarray, densities: np.ndarray
) -> np.ndarray:
    feature = np.zeros(288, dtype=np.uint8)
    feature[0:8].view(np.int64)[0] = feature.size
    feature[8:16].view(np.uint64)[0] = densities.size
    feature[16:20].view(np.uint32)[0] = densities.itemsize
    feature[28:32].view(np.uint32)[0] = 1
    feature[32:39] = np.frombuffer(b"density", dtype=np.uint8)
    table = np.concatenate([feature, densities.view(np.uint8)])

    head = np.zeros(first.size + -(-table.size // 32) * 32, dtype=np.uint8)
    head[: first.size] = first
    head[first.size : first.size + table.size] = table
    head[28:32].view(np.uint32)[0] = 2
    head[32:40].view(np.uint64)[0] = head.size
    head[640:648].view(np.int64)[0] = first.size
    head[648:652].view(np.uint32)[0] = 1

    tail = second.copy()
    tail[24:32].view(np.uint32)[:] = [1, 2]
    return np.concatenate([head, tail])


def test_allocates_boxes_in_index_and_world_space(device: cc.Device) -> None:
    by_index = cc.Volume.allocate((-9, 0, 0), (8, 7, 7), voxel_size=0.5)
    by_world = cc.Volume.allocate(
        (-3.5, 1.0, 1.0),
        (5.0, 4.5, 4.5),
        voxel_size=0.5,
        translation=cc.vec3(1.0, 1.0, 1.0),
        points_in_world_space=True,
    )

    tiles = [[-16, 0, 0], [-8, 0, 0], [0, 0, 0], [8, 0, 0]]
    assert by_index.device == device
    assert by_index.get_tile_count() == 4
    assert by_index.get_voxel_count() == 4 * 512
    assert sorted_rows(by_index.get_tiles()) == tiles
    assert sorted_rows(by_world.get_tiles()) == tiles
    assert by_world.get_voxel_size() == [0.5, 0.5, 0.5]
    assert type(by_world.get_voxel_size()) is cc.vec3


def test_samples_a_numpy_ramp_from_a_runtime_kernel(sample_floats: cc.Kernel) -> None:
    ramp = np.fromfunction(lambda i, j, k: i + 2 * j + 4 * k, (8, 8, 8), dtype=np.float64)
    volume = cc.Volume.load_from_numpy(
        ramp, min_world=(1.0, 0.0, 0.0), voxel_size=0.5, bg_value=-1.0
    )
    points = cc.array([[1.25, 2.5, 3.75], [-0.5, 0.0, 0.0]], dtype=cc.vec3)
    linear = cc.zeros(2, dtype=cc.float32)
    gradients = cc.zeros(2, dtype=cc.vec3)
    closest = cc.zeros(2, dtype=cc.float32)

    cc.launch(sample_floats, 2, inputs=[volume.id, points, linear, gradients, closest])

    assert volume.dtype is cc.float32
    assert not volume.is_index
    assert linear.list() == [21.25, -0.5]
    assert gradients.list()[0] == [1.0, 2.0, 4.0]
    assert closest.list() == [23.0, -1.0]


@pytest.mark.parametrize(
    ("bg_value", "dtype"),
    [
        (3, cc.int32),
        (np.uint32(3), cc.uint32),
        (np.int64(3), cc.int64),
        (0.5, cc.float32),
        (np.float64(0.5), cc.float64),
        ((1.0, 2.0, 3.0), cc.vec3),
        (np.array([1.0, 2.0, 3.0]), cc.vec3d),
        ((1.0, 2.0, 3.0, 4.0), cc.vec4),
        (np.array([1.0, 2.0, 3.0, 4.0]), cc.vec4d),
    ],
)
def test_chooses_the_value_type_from_the_background(bg_value: object, dtype: type) -> None:
    tiles = cc.array([[0, 0, 0]], dtype=cc.vec3i)

    assert cc.Volume.allocate_by_tiles(tiles, voxel_size=1.0, bg_value=bg_value).dtype is dtype


def test_indexes_tiles_without_a_background() -> None:
    tiles = cc.array([[0, 0, 0], [8, 0, 8]], dtype=cc.vec3i)

    volume = cc.Volume.allocate_by_tiles(tiles, 1.0, bg_value=None)

    assert volume.is_index
    assert volume.dtype is None
    assert volume.get_voxel_count() == 2 * 512


def test_indexes_voxels_and_lists_them_into_given_arrays() -> None:
    volume = cc.Volume.allocate_by_voxels(cc.array(VOXELS, dtype=cc.int32), voxel_size=1.0)
    voxels = cc.zeros((4, 3), dtype=cc.int32)

    listed = volume.get_voxels(out=voxels)
    stats = volume.get_active_stats()

    assert sorted_rows(listed) == sorted(VOXELS)
    assert sorted_rows(voxels) == sorted(VOXELS)
    assert isinstance(stats, cc.Volume.ActiveStats)
    assert stats.voxel_count == 4
    assert (stats.leaf_node_count, stats.lower_node_count, stats.upper_node_count) == (2, 2, 2)
    with pytest.raises(cc.ArgumentError, match="4 vec3i"):
        volume.get_voxels(out=cc.zeros(3, dtype=cc.vec3i))


def test_wraps_grid_bytes_with_or_without_copying() -> None:
    volume = cc.Volume.allocate_by_voxels(cc.array(VOXELS, dtype=cc.vec3i), voxel_size=1.0)

    shared = cc.Volume(volume.array(), copy=False)
    copied = cc.Volume(volume.array())

    assert shared.id == volume.id
    assert copied.id != volume.id
    assert sorted_rows(copied.get_voxels()) == sorted(VOXELS)


def test_takes_a_transform_instead_of_a_voxel_size() -> None:
    tiles = cc.array([[0, 0, 0]], dtype=cc.vec3i)
    transform = [[0.5, 0.0, 0.0], [0.0, 2.0, 0.0], [0.0, 0.0, 4.0]]

    volume = cc.Volume.allocate_by_tiles(tiles, transform=transform)
    from_value = cc.Volume.allocate_by_tiles(tiles, transform=cc.mat33(transform))

    assert volume.get_voxel_size() == [0.5, 2.0, 4.0]
    assert from_value.get_voxel_size() == [0.5, 2.0, 4.0]
    with pytest.raises(cc.ArgumentError, match="Only one"):
        cc.Volume.allocate_by_tiles(tiles, voxel_size=1.0, transform=transform)
    with pytest.raises(cc.ArgumentError, match="Either"):
        cc.Volume.allocate_by_tiles(tiles)
    with pytest.raises(cc.ArgumentError, match="finite and positive"):
        cc.Volume.allocate_by_tiles(tiles, voxel_size=0.0)
    with pytest.raises(cc.ArgumentError, match="volume background"):
        cc.Volume.allocate_by_tiles(tiles, voxel_size=1.0, bg_value="zero")


def test_saves_and_loads_nvdb_files_from_paths_files_and_buffers(tmp_path: pathlib.Path) -> None:
    volume = allocate_floats()
    grid = volume.array().numpy()
    path = tmp_path / "grid.nvdb"

    for codec in ("none", "zip", cc.VolumeCodec.ZIP):
        assert volume.save_to_nvdb(path, codec) == path
        data = path.read_bytes()
        with path.open("rb") as file:
            loaded = [
                cc.Volume.load_from_nvdb(path),
                cc.Volume.load_from_nvdb(str(path)),
                cc.Volume.load_from_nvdb(data),
                cc.Volume.load_from_nvdb(memoryview(data)),
                cc.Volume.load_from_nvdb(file),
            ]

        assert all(np.array_equal(each.array().numpy(), grid) for each in loaded)


def test_describes_the_grid() -> None:
    volume = allocate_floats()

    info = volume.get_grid_info()

    assert isinstance(info, cc.Volume.GridInfo)
    assert (info.name, info.grid_index, info.grid_count, info.type_str) == ("", 0, 1, "float")
    assert info.size_in_bytes == volume.array().shape[0]
    assert info.translation == [1.0, 2.0, 3.0]
    assert info.transform_matrix == [[0.5, 0.0, 0.0], [0.0, 0.5, 0.0], [0.0, 0.0, 0.5]]
    assert type(info.transform_matrix) is cc.mat33
    assert volume.get_feature_array_count() == 0
    assert volume.load_next_grid() is None


def test_reads_feature_arrays_and_later_grids() -> None:
    tiles = cc.array(VOXELS, dtype=cc.vec3i)
    first = cc.Volume.allocate_by_tiles(tiles, voxel_size=1.0, bg_value=2.5).array().numpy()
    second = cc.Volume.allocate_by_voxels(tiles, voxel_size=1.0).array().numpy()
    densities = np.array([1.5, -2.0, 4.0], dtype=np.float32)

    volume = cc.Volume(cc.array(join_grids_with_densities(first, second, densities)))
    info = volume.get_feature_array_info(0)
    later = volume.load_next_grid()

    assert isinstance(info, cc.Volume.FeatureArrayInfo)
    assert (info.name, info.type_str) == ("density", "float")
    assert (info.value_size, info.value_count) == (4, 3)
    assert info.ptr == volume.id + first.size + 288
    assert volume.feature_array(0).dtype is cc.float32
    assert volume.feature_array(0).numpy().tolist() == densities.tolist()
    assert volume.feature_array(0, dtype=cc.uint8).shape == (12,)
    with pytest.raises(cc.IndexError):
        volume.feature_array(1)
    assert later is not None
    assert later.get_grid_info().grid_index == 1
    assert later.is_index
    assert later.load_next_grid() is None


def test_rejects_blosc_unknown_codecs_and_foreign_bytes(tmp_path: pathlib.Path) -> None:
    volume = allocate_floats()
    path = tmp_path / "grid.nvdb"

    with pytest.raises(cc.UnsupportedError, match="zip"):
        volume.save_to_nvdb(path, "blosc")
    with pytest.raises(cc.ArgumentError, match="'lz4'"):
        volume.save_to_nvdb(path, "lz4")  # type: ignore[arg-type]
    with pytest.raises(cc.ArgumentError, match="NanoVDB file header"):
        cc.Volume.load_from_nvdb(b"plain text that is long enough to hold a header")


SAMPLE_VOXELS = """
#include "chrono_compute/spatial/volume/Volume.slang"

[Differentiable]
[shader("compute")]
[numthreads(1, 1, 1)]
void SampleVoxels(uniform uint64_t volume, uniform GradArrayView<float> voxels, uniform GradArrayView<float> value)
{
    value[0] = VolumeSampleIndex<float>(volume, Vec3(0.25, 0.0, 0.0), volume_linear, voxels, 0.0);
}
"""


def test_differentiates_samples_by_the_voxel_values(device: cc.Device) -> None:
    kernel = cc.Module(SAMPLE_VOXELS).get_kernel("SampleVoxels")
    points = cc.array([[0, 0, 0], [1, 0, 0]], dtype=cc.vec3i, device=device)
    volume = cc.Volume.allocate_by_voxels(points, voxel_size=1.0)
    voxels = cc.array([2.0, 4.0], dtype=cc.float32, device=device, requires_grad=True)
    value = cc.zeros(1, device=device, requires_grad=True)

    with cc.Tape() as tape:
        cc.launch(kernel, 1, inputs=[volume, voxels, value])
    tape.backward(value)

    assert voxels.grad is not None
    assert value.list() == [2.5]
    assert voxels.grad.list() == [0.75, 0.25]


def active_tiles(volume: cc.Volume, stream: cc.Stream | None = None) -> list[list[int]]:
    count = volume.get_active_stats(stream=stream).leaf_node_count
    return sorted(volume.get_tiles(stream=stream).numpy(stream=stream)[:count].tolist())


def test_counts_its_rebuilds() -> None:
    tiles = cc.array([[0, 0, 0]], dtype=cc.vec3i)
    volume = cc.Volume.allocate_by_tiles(tiles, voxel_size=1.0, max_tiles=2)
    revision = volume.revision

    volume.rebuild(tiles)

    assert volume.revision == revision + 1


def test_rebuilds_in_place_within_the_reserved_capacity() -> None:
    tiles = cc.array([[0, 0, 0], [8, 0, 8]], dtype=cc.vec3i)
    volume = cc.Volume.allocate_by_tiles(tiles, voxel_size=1.0, bg_value=1.5, max_tiles=4)
    address = volume.id
    status = cc.full(1, 7, dtype=cc.uint32)

    returned = volume.rebuild(
        cc.array([[0, 0, 0], [16, 0, 0], [0, 8, 0]], dtype=cc.vec3i), status=status
    )
    info = volume.get_rebuild_info()

    assert volume.is_rebuildable
    assert volume.id == address
    assert returned is not None and returned.ptr == status.ptr
    assert status.numpy().tolist() == [cc.Volume.REBUILD_SUCCESS]
    assert volume.rebuild(tiles) is None
    assert active_tiles(volume) == [[0, 0, 0], [8, 0, 8]]
    volume.rebuild(cc.array([[0, 0, 0], [16, 0, 0], [0, 8, 0]], dtype=cc.vec3i))
    assert active_tiles(volume) == [[0, 0, 0], [0, 8, 0], [16, 0, 0]]
    assert isinstance(info, cc.Volume.RebuildInfo)
    assert (info.kind, info.max_leaf_node_count, info.max_voxel_count) == ("tiles", 4, 4 * 512)
    assert volume.get_tile_count() == 4
    assert cc.Volume.allocate_by_tiles(tiles, voxel_size=1.0).get_rebuild_info().kind is None


def test_flags_exceeded_capacities_and_skips_masked_points() -> None:
    status = cc.zeros(1, dtype=cc.uint32)
    points = cc.array([[0, 0, 0], [8, 0, 0], [0, 8, 0]], dtype=cc.vec3i)
    volume = cc.Volume.allocate_by_voxels(
        points, voxel_size=1.0, max_active_voxels=2, max_leaf_nodes=4, status=status
    )

    flagged = status.numpy().tolist()
    volume.rebuild(points, status=status, point_mask=cc.array([1, 0, 1], dtype=cc.int32))

    assert flagged == [cc.Volume.REBUILD_VOXEL_CAPACITY_EXCEEDED]
    assert status.numpy().tolist() == [cc.Volume.REBUILD_SUCCESS]
    assert sorted_rows(volume.get_voxels())[: volume.get_active_stats().voxel_count] == [
        [0, 0, 0],
        [0, 8, 0],
    ]
    assert volume.get_rebuild_info().kind == "voxels"


def test_replays_a_captured_rebuild_like_an_eager_one(device: cc.Device) -> None:
    stream = cc.Stream(device)
    tiles = cc.array([[0, 0, 0]], dtype=cc.vec3i, device=device, stream=stream)
    moved = cc.array([[8, 8, 8], [-8, 0, 0]], dtype=cc.vec3i, device=device, stream=stream)
    captured = cc.Volume.allocate_by_tiles(tiles, 1.0, max_tiles=2, stream=stream)
    eager = cc.Volume.allocate_by_tiles(tiles, 1.0, max_tiles=2, stream=stream)

    with cc.ScopedCapture(stream=stream) as capture:
        captured.rebuild(moved, stream=stream)
    assert capture.graph is not None
    cc.capture_launch(capture.graph, stream)
    eager.rebuild(moved, stream=stream)

    assert active_tiles(captured, stream) == [[-8, 0, 0], [8, 8, 8]]
    assert np.array_equal(
        captured.array().numpy(stream=stream), eager.array().numpy(stream=stream)
    )


def test_rejects_rebuilding_fixed_volumes_and_bad_capacities() -> None:
    tiles = cc.array([[0, 0, 0]], dtype=cc.vec3i)

    with pytest.raises(cc.ArgumentError, match="allocated with a capacity"):
        cc.Volume.allocate_by_tiles(tiles, voxel_size=1.0).rebuild(tiles)
    with pytest.raises(cc.ArgumentError, match="between 1 and"):
        cc.Volume.allocate_by_tiles(tiles, voxel_size=1.0, max_tiles=0)
