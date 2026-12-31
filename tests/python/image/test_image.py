# SPDX-License-Identifier: BSD-3-Clause
import numpy as np
import pytest

import chrono_compute as cc

COLOR_POSITIONS = """
#include "chrono_compute/image/Colors.slang"
#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/runtime/types/Vector.h"

using namespace chrono_compute::image;

[shader("compute")]
[numthreads(1, 1, 1)]
void ColorPositions(uniform ArrayView<float> positions,
                    uniform ArrayView<Vec3ub> colors,
                    uint3 thread: SV_DispatchThreadID)
{
    int item = int(thread.x);
    colors[item] = Vec3ub(PackUnorm8(MapColor(Colormap::Turbo, positions[item])));
}
"""


def test_packs_an_array_with_a_channel_dimension() -> None:
    pixels = cc.array(np.full((2, 3, 4), 0.5, dtype=np.float32), dtype=cc.float32)

    packed = cc.image.pack_rgb8(pixels)

    assert packed.dtype is cc.vec3ub
    assert packed.shape == (2, 3)
    np.testing.assert_array_equal(packed.numpy(), np.full((2, 3, 3), 128))


def test_encodes_linear_colors_with_exposure() -> None:
    pixels = cc.array([[0.25, 0.5, 0.0, 1.0]], dtype=cc.vec4)

    encoded = cc.image.encode_srgb(pixels, exposure=1.0).numpy()

    np.testing.assert_allclose(encoded, [[188, 255, 0, 255]], atol=1)


def test_colors_scalars_by_the_chosen_range_and_map() -> None:
    depth = cc.array([[1.0, 10.0, 100.0, np.inf]], dtype=cc.float32)

    logarithmic = cc.image.colorize_scalars(depth, scale=cc.image.Scale.LOG, reversed=True)
    turbo = cc.image.colorize_scalars(depth, colormap=cc.image.Colormap.TURBO, low=1.0, high=100.0)

    np.testing.assert_array_equal(logarithmic.numpy()[0, :, 0], [255, 128, 0, 0])
    np.testing.assert_array_equal(turbo.numpy()[0, 0], [35, 23, 27, 255])


def test_measures_the_range_of_scalars() -> None:
    depth = cc.array([[-1.0, 10.0, 100.0, np.inf]], dtype=cc.float32)

    linear = cc.image.measure_range(depth)
    logarithmic = cc.image.measure_range(depth, scale=cc.image.Scale.LOG)

    assert linear.numpy().tolist() == [-1.0, 100.0]
    assert logarithmic.numpy().tolist() == [10.0, 100.0]


def test_colors_directions_and_ids() -> None:
    normals = cc.array([[0.0, 0.0, 1.0], [0.0, 0.0, 0.0]], dtype=cc.vec3)
    ids = cc.array([-1, 4, 4, 5], dtype=cc.int32)

    normal_colors = cc.image.colorize_directions(normals).numpy()
    id_colors = cc.image.colorize_ids(ids, background=-1).numpy()

    np.testing.assert_array_equal(normal_colors, [[128, 128, 255, 255], [0, 0, 0, 255]])
    np.testing.assert_array_equal(id_colors[0], [0, 0, 0, 255])
    np.testing.assert_array_equal(id_colors[1], id_colors[2])
    assert (id_colors[2] != id_colors[3]).any()


def test_outlines_the_chosen_ids() -> None:
    ids = cc.array([[0, 1, -1, -1]], dtype=cc.int32)
    image = cc.zeros((1, 4), dtype=cc.vec4ub)

    cc.image.outline_ids(
        ids, cc.array([0, 1], dtype=cc.uint8), image, color=cc.vec3(0.0, 1.0, 0.0), width=1
    )

    np.testing.assert_array_equal(image.numpy()[0, :, 1], [255, 0, 255, 0])


def test_dashes_outlines_where_other_ids_cover_them() -> None:
    ids = cc.array([[1, 1, 1, 1]], dtype=cc.int32)
    visible_ids = cc.array([[-1, -1, -1, -1], [1, 0, 0, 0]], dtype=cc.int32)
    image = cc.zeros((2, 4), dtype=cc.vec4ub)

    cc.image.outline_ids(
        ids,
        cc.array([0, 1], dtype=cc.uint8),
        image,
        width=1,
        dash_length=1,
        visible_ids=visible_ids,
        window_origin=(0, 1),
    )

    np.testing.assert_array_equal(image.numpy()[:, :, 3], [[255, 255, 255, 0], [0, 0, 0, 0]])


def test_writes_into_a_given_output_on_a_given_stream(device: cc.Device) -> None:
    stream = cc.Stream(device)
    values = cc.array([0.0, 1.0], dtype=cc.float32)
    out = cc.zeros(2, dtype=cc.vec4ub)
    device.synchronize()

    returned = cc.image.colorize_scalars(values, out=out, stream=stream)
    stream.synchronize()

    assert returned.ptr == out.ptr
    np.testing.assert_array_equal(out.numpy()[:, 0], [0, 255])


def test_rejects_an_output_of_another_shape() -> None:
    pixels = cc.zeros((2, 2), dtype=cc.vec4)

    with pytest.raises(cc.ArgumentError, match="one vec3ub pixel"):
        cc.image.pack_rgb8(pixels, out=cc.zeros((2, 1), dtype=cc.vec3ub))


def test_kernels_share_the_colormaps() -> None:
    positions = cc.array([0.0, 0.3, 1.0], dtype=cc.float32)
    colors = cc.zeros(3, dtype=cc.vec3ub)
    kernel = cc.Module(COLOR_POSITIONS).get_kernel("ColorPositions")

    cc.launch(kernel, 3, inputs=[positions, colors])

    expected = cc.image.colorize_scalars(positions, colormap=cc.image.Colormap.TURBO)
    np.testing.assert_array_equal(colors.numpy(), expected.numpy()[:, :3])


def test_converts_a_color_between_linear_and_srgb() -> None:
    encoded = cc.image.linear_to_srgb(cc.vec3(0.0, 0.18, 1.0))

    assert list(encoded) == pytest.approx([0.0, 0.4613561, 1.0], abs=1e-6)
    assert list(cc.image.srgb_to_linear(encoded)) == pytest.approx([0.0, 0.18, 1.0], abs=1e-6)


def test_encodes_linear_colors_for_hdr10_windows() -> None:
    pixels = cc.array([[1.0, 1.0, 1.0, 0.5]], dtype=cc.vec4)

    encoded = cc.image.encode_hdr10(pixels)

    np.testing.assert_allclose(encoded.numpy()[0], [0.580689, 0.580689, 0.580689, 0.5], atol=1e-4)


def test_decodes_an_srgb_image() -> None:
    pixels = cc.array(np.array([[[0, 118, 255, 128]]], dtype=np.uint8))

    decoded = cc.image.decode_srgb(pixels)

    np.testing.assert_allclose(decoded.numpy()[0, 0], [0.0, 0.181164, 1.0, 0.501961], atol=1e-5)
    np.testing.assert_array_equal(cc.image.encode_srgb(decoded).numpy()[0, 0], [0, 118, 255, 128])
