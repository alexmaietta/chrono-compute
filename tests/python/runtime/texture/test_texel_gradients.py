# SPDX-License-Identifier: BSD-3-Clause
import numpy as np

import chrono_compute as cc

SOURCE = """
#include "chrono_compute/runtime/array/GradArrayView.h"
#include "chrono_compute/runtime/texture/TextureSampling.slang"

[Differentiable]
[shader("compute")]
[numthreads(1, 1, 1)]
void sample_center(uniform Texture2DView texture, uniform GradArrayView<float> samples)
{
    samples[0] = texture.Sample(float2(0.5f), 1.0f).x;
}
"""


def test_texels_collect_gradients_through_mip_levels(
    device: cc.Device, mode: cc.TextureMode
) -> None:
    kernel = cc.Module(SOURCE).get_kernel("sample_center")
    image = cc.array(np.ones((2, 2), dtype=np.float32), device=device, requires_grad=True)
    samples = cc.zeros(1, dtype=cc.float32, device=device, requires_grad=True)
    tape = cc.Tape()

    with tape:
        texture = cc.Texture2D(image, num_mip_levels=0, mode=mode)
        cc.launch(kernel, 1, [texture, samples], stream=device.stream)
    tape.backward(samples)

    assert texture.requires_grad
    assert image.grad is not None
    np.testing.assert_allclose(image.grad.numpy(), np.full((2, 2), 0.25))


def test_byte_texels_collect_float_gradients(device: cc.Device) -> None:
    kernel = cc.Module(SOURCE).get_kernel("sample_center")
    texture = cc.Texture2D(
        np.zeros((2, 2), dtype=np.uint8), num_mip_levels=0, requires_grad=True, device=device
    )
    samples = cc.zeros(1, dtype=cc.float32, device=device, requires_grad=True)
    tape = cc.Tape()

    with tape:
        texture.generate_mips(device.stream)
        cc.launch(kernel, 1, [texture, samples], stream=device.stream)
    tape.backward(samples)

    grad = texture.get_grad()
    assert grad is not None and grad.dtype == cc.float32
    np.testing.assert_allclose(grad.numpy(), np.full((2, 2), 0.25))


@cc.struct
class Decal:
    image: cc.Texture2D
    gain: float


SHADE_DECAL = """
#include "chrono_compute/runtime/array/GradArrayView.h"

[Differentiable]
[shader("compute")]
[numthreads(1, 1, 1)]
void shade_decal(uniform Decal decal, uniform GradArrayView<float> shade)
{
    shade[0] = decal.gain * decal.image.Load(int2(0)).x;
}
"""


def test_a_tape_follows_textures_inside_structs(device: cc.Device) -> None:
    kernel = cc.Module(SHADE_DECAL, structs=[Decal]).get_kernel("shade_decal")
    image = cc.Texture2D(np.ones((1, 1), dtype=np.float32), requires_grad=True, device=device)
    grad = image.get_grad()
    shade = cc.zeros(1, dtype=cc.float32, device=device, requires_grad=True)
    tape = cc.Tape()

    with tape:
        cc.launch(kernel, 1, [Decal(image=image, gain=3.0), shade], stream=device.stream)
    del image
    tape.backward(shade)

    assert grad is not None
    assert grad.list() == [3.0]
    tape.zero()
    assert grad.list() == [0.0]


SHADE_DECALS = """
#include "chrono_compute/runtime/array/GradArrayView.h"

[Differentiable]
[shader("compute")]
[numthreads(1, 1, 1)]
void shade_decals(uniform ArrayView<Decal> decals, uniform GradArrayView<float> shades, uint3 thread: SV_DispatchThreadID)
{
    int decal = int(thread.x);
    if (decal < Length(decals))
        shades[decal] = decals[decal].gain * decals[decal].image.Load(int2(0)).x;
}
"""


def test_a_tape_follows_textures_listed_with_a_struct_array(device: cc.Device) -> None:
    kernel = cc.Module(SHADE_DECALS, structs=[Decal]).get_kernel("shade_decals")
    images = [
        cc.Texture2D(np.ones((1, 1), dtype=np.float32), requires_grad=True, device=device)
        for _ in range(2)
    ]
    grads = [image.get_grad() for image in images]
    layers = [Decal(image=images[0], gain=3.0), Decal(image=images[1], gain=4.0)]
    decals = cc.KernelArgument(cc.array(layers, dtype=Decal, device=device), resources=images)
    shades = cc.zeros(2, dtype=cc.float32, device=device, requires_grad=True)
    tape = cc.Tape()

    with tape:
        cc.launch(kernel, 2, [decals, shades], stream=device.stream)
    assert len(decals.textures) == 2
    del images, layers, decals
    tape.backward(grads={shades: cc.ones(2, dtype=cc.float32, device=device)})

    assert [grad.list() for grad in grads if grad is not None] == [[3.0], [4.0]]
    tape.zero()
    assert [grad.list() for grad in grads if grad is not None] == [[0.0], [0.0]]


def test_a_texture_tracks_gradients_when_asked(device: cc.Device) -> None:
    tracked = cc.Texture2D(
        np.ones((2, 2), dtype=np.float32), num_mip_levels=0, requires_grad=True, device=device
    )
    plain = cc.Texture2D(np.ones((2, 2), dtype=np.float32), device=device)

    base = tracked.get_grad()
    coarse = tracked.get_grad(level=1)
    every_level = tracked.get_grad_texels()

    assert base is not None and base.shape == (2, 2)
    assert coarse is not None and coarse.shape == (1, 1)
    assert every_level is not None and every_level.shape == (5,)
    assert not plain.requires_grad and plain.get_grad() is None
