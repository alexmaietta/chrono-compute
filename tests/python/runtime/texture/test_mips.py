# SPDX-License-Identifier: BSD-3-Clause
import numpy as np

import chrono_compute as cc


def box_filter_like_warp(level: np.ndarray, axes: list[int]) -> np.ndarray:
    averaged = level.astype(np.float64)
    for axis in axes:
        size = averaged.shape[axis]
        if size == 1:
            continue
        even = np.take(averaged, np.arange(size // 2) * 2, axis=axis)
        odd = np.take(averaged, np.minimum(np.arange(size // 2) * 2 + 1, size - 1), axis=axis)
        averaged = (even + odd) * 0.5
    if np.issubdtype(level.dtype, np.integer):
        info = np.iinfo(level.dtype)
        return np.clip(np.rint(averaged), info.min, info.max).astype(level.dtype)
    return averaged.astype(level.dtype)


def test_builds_mip_levels_from_data_like_warp(device: cc.Device) -> None:
    rng = np.random.default_rng(7)
    image = rng.integers(0, 65536, size=(5, 7, 2), dtype=np.uint16)
    texture = cc.Texture2D(image, num_mip_levels=0, device=device)

    expected = image
    for level in range(1, texture.num_mip_levels):
        expected = box_filter_like_warp(expected, [1, 0])
        copied = cc.zeros(expected.shape, dtype=cc.uint16, device=device)
        texture.copy_to(copied, level=level)
        np.testing.assert_array_equal(copied.numpy(), expected, err_msg=f"level {level}")
    assert texture.num_mip_levels == 3


def test_regenerates_levels_after_rewriting_the_base(device: cc.Device) -> None:
    texture = cc.Texture3D(
        width=2,
        height=2,
        depth=2,
        num_channels=1,
        dtype=cc.float32,
        num_mip_levels=2,
        device=device,
    )
    volume = np.arange(8, dtype=np.float32).reshape(2, 2, 2) * 0.25
    copied = cc.zeros((1, 1, 1), dtype=cc.float32, device=device)

    texture.copy_from(volume)
    texture.generate_mips()
    texture.copy_to(copied, level=1)

    np.testing.assert_array_equal(copied.numpy(), box_filter_like_warp(volume, [2, 1, 0]))
