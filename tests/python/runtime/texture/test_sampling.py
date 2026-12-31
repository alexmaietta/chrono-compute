# SPDX-License-Identifier: BSD-3-Clause
import functools

import numpy as np
import pytest

import chrono_compute as cc

SAMPLE_IMAGE = """
#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/runtime/types/TextureView.h"

[shader("compute")]
[numthreads(64, 1, 1)]
void SampleImage(uniform Texture2DView texture,
                 uniform ArrayView<float, 2> coords,
                 uniform ArrayView<float, 2> texels,
                 uint3 thread: SV_DispatchThreadID)
{
    int index = int(thread.x);
    if (index >= coords.shape[0])
        return;

    float4 texel = texture.Sample(float2(coords[index, 0], coords[index, 1]));
    [ForceUnroll]
    for (int channel = 0; channel < 4; ++channel)
        texels[index, channel] = texel[channel];
}
"""


@functools.cache
def sample_image() -> cc.Kernel:
    return cc.Module(SAMPLE_IMAGE).get_kernel("SampleImage")


def sample(texture: cc.Texture2D, coords: list[list[float]], device: cc.Device) -> np.ndarray:
    positions = cc.array(np.array(coords, dtype=np.float32), device=device)
    texels = cc.zeros((len(coords), 4), dtype=cc.float32, device=device)
    cc.launch(sample_image(), len(coords), inputs=[texture, positions, texels])
    return texels.numpy()


def test_samples_nearest_and_linear_like_warp(device: cc.Device, mode: cc.TextureMode) -> None:
    data = np.array([[0.0, 1.0], [2.0, 3.0]], dtype=np.float32)
    closest = cc.Texture2D(data, filter_mode=cc.TextureFilterMode.CLOSEST, mode=mode, device=device)
    linear = cc.Texture2D(data, filter_mode=cc.TextureFilterMode.LINEAR, mode=mode, device=device)

    centers = sample(closest, [[0.25, 0.25], [0.75, 0.25], [0.25, 0.75], [0.75, 0.75]], device)
    blends = sample(linear, [[0.5, 0.5], [0.5, 0.25], [0.25, 0.5]], device)

    np.testing.assert_allclose(centers[:, 0], [0.0, 1.0, 2.0, 3.0], atol=1e-5)
    np.testing.assert_allclose(blends[:, 0], [1.5, 0.5, 1.0], atol=1e-4)
    assert (closest.filter_mode, closest.mip_filter_mode) == (
        cc.TextureFilterMode.CLOSEST,
        cc.TextureFilterMode.LINEAR,
    )


def test_samples_each_channel_of_normalized_texels(device: cc.Device) -> None:
    data = np.array([[[0, 65535], [65535, 0]]], dtype=np.uint16)
    texture = cc.Texture2D(data, device=device)

    texels = sample(texture, [[0.5, 0.5]], device)

    np.testing.assert_allclose(texels[0], [0.5, 0.5, 0.0, 1.0], atol=1e-3)
    assert texture.num_channels == 2


def test_takes_per_axis_address_modes_and_texel_space_coords(device: cc.Device) -> None:
    data = np.array([[10.0, 20.0, 30.0, 40.0]], dtype=np.float32)
    texture = cc.Texture2D(
        data,
        filter_mode=cc.TextureFilterMode.CLOSEST,
        address_mode=(cc.TextureAddressMode.WRAP, cc.TextureAddressMode.BORDER),
        address_mode_v=cc.TextureAddressMode.CLAMP,
        normalized_coords=False,
        device=device,
    )

    texels = sample(texture, [[-1.5, 0.5], [5.5, 3.0]], device)

    np.testing.assert_array_equal(texels[:, 0], [30.0, 20.0])
    assert (texture.address_mode_u, texture.address_mode_v) == (
        cc.TextureAddressMode.WRAP,
        cc.TextureAddressMode.CLAMP,
    )
    assert not texture.normalized_coords


def test_reflects_texture_parameters() -> None:
    parameter = sample_image().parameters[0]

    assert parameter.type.kind == cc.ParameterKind.TEXTURE_2D
    assert parameter.type.name == "Texture2DView"


def test_rejects_textures_of_another_kind_and_blended_integers(device: cc.Device) -> None:
    volume = cc.Texture3D(
        width=1, height=1, depth=1, num_channels=1, dtype=cc.float32, device=device
    )
    positions = cc.zeros((1, 2), dtype=cc.float32, device=device)
    texels = cc.zeros((1, 4), dtype=cc.float32, device=device)

    with pytest.raises(cc.ArgumentError, match="pass a Texture2D"):
        cc.launch(sample_image(), 1, inputs=[volume, positions, texels])
    with pytest.raises(cc.ArgumentError, match="closest"):
        cc.Texture2D(
            np.zeros((1, 1), dtype=np.int32), filter_mode=cc.TextureFilterMode.LINEAR, device=device
        )


@cc.struct
class Decal:
    image: cc.Texture2D
    gain: float


SHADE_DECALS = """
#include "chrono_compute/runtime/types/ArrayView.h"

[shader("compute")]
[numthreads(1, 1, 1)]
void ShadeDecals(uniform ArrayView<Decal> decals, uniform Decal extra, uniform ArrayView<float> shades)
{
    shades[0] = decals[0].image.Sample(float2(0.5)).x * decals[0].gain;
    shades[1] = extra.image.Sample(float2(0.5)).x * extra.gain;
}
"""


def test_holds_textures_in_struct_classes_like_warp(device: cc.Device) -> None:
    kernel = cc.Module(SHADE_DECALS, structs=[Decal]).get_kernel("ShadeDecals")
    first = cc.Texture2D(np.full((1, 1), 3.0, dtype=np.float32), device=device)
    second = cc.Texture2D(np.full((1, 1), 5.0, dtype=np.float32), device=device)
    decals = cc.array([Decal(image=first, gain=2.0)], dtype=Decal, device=device)
    shades = cc.zeros(2, dtype=cc.float32, device=device)

    cc.launch(kernel, 1, inputs=[decals, Decal(image=second, gain=0.5), shades])

    assert shades.list() == [6.0, 2.5]
    assert cc.DataType(Decal).fields[0].dtype is cc.Texture2D
    assert cc.DataType(cc.Texture2D).name == "Texture2DView"


def test_describes_slang_structs_that_hold_textures(device: cc.Device) -> None:
    kernel = cc.Module(
        """
#include "chrono_compute/runtime/types/TextureView.h"

struct Sticker
{
    TextureCubeView sky;
    float gain;
};

[shader("compute")]
[numthreads(1, 1, 1)]
void Inspect(uniform Sticker sticker)
{
}
"""
    ).get_kernel("Inspect")
    dtype = kernel.parameters[0].type.dtype

    assert dtype.__name__ == "Sticker"
    assert cc.DataType(dtype).fields[0].dtype is cc.TextureCube
    assert cc.DataType(dtype).size == 40


STORE_TEXEL = """
#include "chrono_compute/runtime/types/TextureView.h"

[shader("compute")]
[numthreads(1, 1, 1)]
void StoreTexel(uniform Texture2DView texture, uniform float value)
{
    texture.Store(int2(1, 0), float4(value, 0.0f, 0.0f, 0.0f), 1);
}
"""


def test_stores_texels_from_kernels_like_warp_surfaces(
    device: cc.Device, mode: cc.TextureMode
) -> None:
    texture = cc.Texture2D(
        width=4,
        height=2,
        dtype=cc.float32,
        surface_access=True,
        num_mip_levels=2,
        mode=mode,
        device=device,
    )
    level = cc.zeros((1, 2), dtype=cc.float32, device=device)

    cc.launch(cc.Module(STORE_TEXEL).get_kernel("StoreTexel"), 1, inputs=[texture, 2.5])
    texture.copy_to(level, level=1)

    np.testing.assert_array_equal(level.numpy(), [[0.0, 2.5]])


READ_RED = """
#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/runtime/types/TextureView.h"

[shader("compute")]
[numthreads(1, 1, 1)]
void ReadRed(uniform Texture2DView<Unorm8Texels> texture, uniform ArrayView<float> red)
{
    red[0] = texture.Load(int2(0, 0)).x;
}
"""


@functools.cache
def read_red() -> cc.Kernel:
    return cc.Module(READ_RED).get_kernel("ReadRed")


def test_reads_only_textures_of_a_typed_view_encoding(device: cc.Device) -> None:
    red = cc.zeros(1, dtype=cc.float32, device=device)
    bytes_texture = cc.Texture2D(
        np.array([[255]], dtype=np.uint8), mode=cc.TextureMode.SOFTWARE, device=device
    )
    float_texture = cc.Texture2D(
        np.array([[1.0]], dtype=np.float32), mode=cc.TextureMode.SOFTWARE, device=device
    )

    cc.launch(read_red(), 1, inputs=[bytes_texture, red])

    assert read_red().parameters[0].type.encoding == cc.TexelEncoding.UNORM8
    assert red.numpy().tolist() == [1.0]
    with pytest.raises(
        cc.ArgumentError,
        match=r"takes Texture2DView<Unorm8Texels> but was given Texture2DView<Float32Texels>",
    ):
        cc.launch(read_red(), 1, inputs=[float_texture, red])
