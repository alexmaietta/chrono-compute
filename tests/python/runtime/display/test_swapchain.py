# SPDX-License-Identifier: BSD-3-Clause
import numpy as np
import pytest

import chrono_compute as cc


@pytest.fixture
def swapchain(device: cc.Device) -> cc.display.Swapchain:
    try:
        return cc.display.Swapchain(device, cc.display.HeadlessSurface(), 64, 48)
    except cc.UnsupportedError:
        pytest.skip("Needs a headless surface")


def test_presents_pixels_from_another_stream(
    device: cc.Device, swapchain: cc.display.Swapchain
) -> None:
    render = cc.Stream(device)
    for frame in range(4):
        pixels = cc.full((48, 64, 4), frame, dtype=cc.uint8, device=device, stream=render)
        swapchain.present(pixels, stream=render)
    device.synchronize()

    assert (swapchain.width, swapchain.height) == (64, 48)


def test_follows_a_resize_on_the_next_present(
    device: cc.Device, swapchain: cc.display.Swapchain
) -> None:
    pixels = cc.array(np.zeros((48, 64, 4), dtype=np.float32), device=device)

    swapchain.resize(32, 24)
    swapchain.present(pixels)
    device.synchronize()

    assert (swapchain.width, swapchain.height) == (32, 24)


def test_lists_and_sets_color_spaces(swapchain: cc.display.Swapchain) -> None:
    offered = swapchain.list_color_spaces()

    swapchain.set_color_space(offered[-1])

    assert cc.display.ColorSpace.SRGB in offered
    assert swapchain.color_space == offered[-1]


def test_rejects_pixels_that_are_not_an_rgba_image(
    device: cc.Device, swapchain: cc.display.Swapchain
) -> None:
    rgb = cc.zeros((48, 64, 3), dtype=cc.uint8, device=device)

    with pytest.raises(cc.ArgumentError):
        swapchain.present(rgb)


@pytest.mark.parametrize("mode", [cc.TextureMode.HARDWARE, cc.TextureMode.SOFTWARE])
def test_presents_a_texture(
    device: cc.Device, swapchain: cc.display.Swapchain, mode: cc.TextureMode
) -> None:
    texels = np.full((48, 64, 4), 128, dtype=np.uint8)
    texture = cc.Texture2D(texels, mode=mode, device=device)

    swapchain.present(texture)
    device.synchronize()

    assert (swapchain.width, swapchain.height) == (64, 48)


def test_describes_native_surfaces_by_address() -> None:
    surface = cc.display.WaylandSurface(display=0x1000, surface=0x2000)

    assert (surface.display, surface.surface) == (0x1000, 0x2000)
    assert cc.display.MetalLayerSurface(layer=0x3000).layer == 0x3000


def test_shows_metal_layers_only_on_metal_devices(device: cc.Device) -> None:
    if device.backend_kind == cc.BackendKind.METAL:
        pytest.skip("Needs a device of another backend")

    with pytest.raises(cc.UnsupportedError):
        cc.display.Swapchain(device, cc.display.MetalLayerSurface(layer=0x3000), 64, 48)


def test_presents_on_the_stream_that_draws(
    device: cc.Device, swapchain: cc.display.Swapchain
) -> None:
    stream = cc.Stream(device, queue_kind=cc.QueueKind.GRAPHICS)
    own = cc.display.Swapchain(stream, cc.display.HeadlessSurface(), 64, 48)
    texture = cc.Texture2D(
        np.zeros((48, 64, 4), dtype=np.uint8), device=device, stream=stream
    )

    own.present(texture, stream=stream)
    stream.synchronize()

    assert own.device == device
