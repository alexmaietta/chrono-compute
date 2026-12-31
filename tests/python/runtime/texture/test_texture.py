# SPDX-License-Identifier: BSD-3-Clause
import numpy as np
import pytest

import chrono_compute as cc


def preferred_mode(device: cc.Device) -> cc.TextureMode:
    if device.supports_hardware_textures:
        return cc.TextureMode.HARDWARE
    return cc.TextureMode.SOFTWARE


def test_builds_from_numpy_like_warp(device: cc.Device) -> None:
    data = np.arange(2 * 3 * 4, dtype=np.uint8).reshape(2, 3, 4)
    texture = cc.Texture2D(data, device=device)
    copied = cc.zeros((2, 3, 4), dtype=cc.uint8, device=device)

    texture.copy_to(copied)

    np.testing.assert_array_equal(copied.numpy(), data)
    assert (texture.ndim, texture.width, texture.height, texture.num_channels) == (2, 3, 2, 4)
    assert texture.dtype is cc.uint8
    assert texture.format == cc.TextureFormat.RGBA8_UNORM
    assert texture.usage & cc.TextureUsage.SAMPLED
    assert not texture.is_mipmapped
    assert texture.mode == preferred_mode(device)
    assert (texture.desc.width, texture.desc.height, texture.desc.format) == (
        3,
        2,
        cc.TextureFormat.RGBA8_UNORM,
    )


def test_allocates_a_full_mip_chain_and_copies_each_level(device: cc.Device) -> None:
    texture = cc.Texture3D(
        width=4,
        height=2,
        depth=2,
        num_channels=1,
        dtype=cc.float32,
        num_mip_levels=0,
        device=device,
    )
    level = np.array([[[0.5, 0.25]]], dtype=np.float32)
    copied = cc.zeros((1, 1, 2), dtype=cc.float32, device=device)

    texture.copy_from(level, level=1)
    texture.copy_to(copied, level=1)

    np.testing.assert_array_equal(copied.numpy(), level)
    assert texture.num_mip_levels == 3
    assert texture.is_mipmapped


def test_copies_a_region_and_keeps_the_rest(device: cc.Device, mode: cc.TextureMode) -> None:
    data = np.arange(3 * 4, dtype=np.float32).reshape(3, 4)
    patch = np.array([[-1.0, -2.0], [-3.0, -4.0]], dtype=np.float32)
    texture = cc.Texture2D(data, mode=mode, device=device)
    copied = cc.zeros((3, 4), dtype=cc.float32, device=device)
    read = cc.zeros((2, 2), dtype=cc.float32, device=device)

    texture.copy_from(patch, offset=(2, 1, 0))
    texture.copy_to(copied)
    texture.copy_to(read, offset=(2, 1, 0))

    expected = data.copy()
    expected[1:3, 2:4] = patch
    np.testing.assert_array_equal(copied.numpy(), expected)
    np.testing.assert_array_equal(read.numpy(), patch)
    with pytest.raises(cc.ArgumentError):
        texture.copy_from(patch, offset=(3, 0, 0))
    with pytest.raises(cc.ArgumentError):
        texture.copy_from(texture, offset=(1, 0, 0))


def test_copies_between_software_and_hardware_textures(device: cc.Device) -> None:
    data = np.arange(2 * 2, dtype=np.float32).reshape(2, 2)
    software = cc.Texture2D(data, mode=cc.TextureMode.SOFTWARE, device=device)
    hardware = cc.Texture2D(width=2, height=2, dtype=cc.float32, device=device)
    copied = cc.zeros((2, 2), dtype=cc.float32, device=device)

    hardware.copy_from(software)
    hardware.copy_to(copied)

    np.testing.assert_array_equal(copied.numpy(), data)
    assert software.mode == cc.TextureMode.SOFTWARE


def test_copies_cube_faces_between_textures(device: cc.Device) -> None:
    faces = np.arange(6 * 2 * 2 * 2, dtype=np.float32).reshape(6, 2, 2, 2)
    source = cc.TextureCube(faces, device=device)
    target = cc.TextureCube(width=2, num_channels=2, dtype=cc.float32, device=device)
    copied = cc.zeros((6, 2, 2, 2), dtype=cc.float32, device=device)

    target.copy_from(source)
    target.copy_to(copied)

    np.testing.assert_array_equal(copied.numpy(), faces)
    assert target.layer_count == 6
    assert target.dimension == cc.TextureDimension.TEXTURE_CUBE


def test_rejects_data_that_disagrees_with_its_arguments(device: cc.Device) -> None:
    data = np.zeros((2, 3), dtype=np.float32)

    with pytest.raises(cc.ArgumentError):
        cc.Texture2D(data, width=4, device=device)
    with pytest.raises(cc.ArgumentError):
        cc.Texture2D(width=2, height=2, num_channels=3, device=device)


def test_builds_compressed_textures_from_blocks(device: cc.Device) -> None:
    blocks = np.arange(2 * 2 * 16, dtype=np.uint8).reshape(2, 2, 16)
    texture = cc.Texture2D(
        blocks, format=cc.TextureFormat.BC7_RGBA_UNORM, num_mip_levels=2, device=device
    )
    copied = cc.zeros((2, 2, 16), dtype=cc.uint8, device=device)

    texture.copy_to(copied)

    np.testing.assert_array_equal(copied.numpy(), blocks)
    assert (texture.width, texture.height, texture.num_channels) == (8, 8, 4)
    assert texture.format == cc.TextureFormat.BC7_RGBA_UNORM
    with pytest.raises(cc.ArgumentError):
        texture.generate_mips()


def test_takes_the_exact_usage_it_is_given(device: cc.Device) -> None:
    if not device.supports_hardware_textures:
        pytest.skip("needs hardware textures")
    usage = cc.TextureUsage.SAMPLED | cc.TextureUsage.COPY_TARGET
    desc = cc.TextureDesc(
        cc.TextureDimension.TEXTURE_2D, 4, cc.TextureFormat.RGBA8_UNORM, usage, height=2
    )

    texture = cc.Texture(desc, device=device)

    assert (texture.width, texture.height) == (4, 2)
    assert texture.usage == usage


def test_picks_a_format_in_place_of_dtype_and_channels(device: cc.Device) -> None:
    texture = cc.Texture2D(
        width=2, height=2, format=cc.TextureFormat.RGBA8_UNORM_SRGB, device=device
    )

    assert (texture.format, texture.dtype, texture.num_channels) == (
        cc.TextureFormat.RGBA8_UNORM_SRGB,
        cc.uint8,
        4,
    )


def test_keeps_cubes_and_compressed_blocks_in_software(device: cc.Device) -> None:
    faces = np.arange(6 * 4, dtype=np.float32).reshape(6, 2, 2)
    blocks = np.arange(16, dtype=np.uint8).reshape(1, 2, 8)
    software = cc.TextureMode.SOFTWARE

    cube = cc.TextureCube(faces, mode=software, device=device)
    compressed = cc.Texture2D(
        blocks, format=cc.TextureFormat.BC1_RGBA_UNORM, mode=software, device=device
    )
    copied = cc.zeros((1, 2, 8), dtype=cc.uint8, device=device)
    compressed.copy_to(copied)

    assert cube.mode == compressed.mode == software
    assert cc.TextureCube(faces, device=device).mode == preferred_mode(device)
    np.testing.assert_array_equal(copied.numpy(), blocks)


def test_samples_the_same_texels_in_another_way(device: cc.Device, mode: cc.TextureMode) -> None:
    texture = cc.Texture2D(np.zeros((2, 2), dtype=np.float32), mode=mode, device=device)

    sampled = texture.with_sampling(
        filter_mode=cc.TextureFilterMode.CLOSEST, address_mode_v=cc.TextureAddressMode.WRAP
    )

    assert isinstance(sampled, cc.Texture2D)
    assert sampled.shares_texels(texture)
    assert sampled.filter_mode == cc.TextureFilterMode.CLOSEST
    assert sampled.address_mode_v == cc.TextureAddressMode.WRAP
    assert texture.filter_mode == cc.TextureFilterMode.LINEAR


def test_has_a_sampled_handle_only_in_the_hardware(
    device: cc.Device, mode: cc.TextureMode
) -> None:
    texture = cc.Texture2D(np.zeros((2, 2), dtype=np.float32), mode=mode, device=device)

    if mode == cc.TextureMode.HARDWARE:
        assert texture.sampled_handle == texture.view[0]
    else:
        with pytest.raises(cc.ArgumentError):
            texture.sampled_handle
