# SPDX-License-Identifier: BSD-3-Clause
import pathlib

import numpy as np
import pytest

import chrono_compute as cc


def test_maps_an_embedded_function(device: cc.Device) -> None:
    values = cc.array([-8.0, 27.0], dtype=cc.float32, device=device)

    roots = cc.map("Cbrt", values, source='#include "chrono_compute/math/Scalars.slang"')

    np.testing.assert_allclose(roots.numpy(), [-2.0, 3.0], rtol=1e-6)


def test_mixes_vectors_and_constants(device: cc.Device) -> None:
    points = cc.array([[1, 2, 3], [4, 5, 6]], dtype=cc.vec3, device=device)

    moved = cc.map(
        "Move",
        points,
        cc.vec3(1, 0, 0),
        2.0,
        source="Vec3 Move(Vec3 p, Vec3 d, float s) { return p + s * d; }",
    )

    assert moved.dtype == cc.vec3
    np.testing.assert_array_equal(moved.numpy(), [[3, 2, 3], [6, 5, 6]])


def test_writes_to_out(device: cc.Device) -> None:
    values = cc.array([-1.0, 0.5, 2.0], dtype=cc.float32, device=device)

    result = cc.map("clamp", values, 0.0, 1.0, out=values)

    assert isinstance(result, cc.array)
    assert values.list() == [0.0, 0.5, 1.0]


def test_refuses_a_mismatched_out(device: cc.Device) -> None:
    values = cc.zeros(3, dtype=cc.float32, device=device)

    with pytest.raises(cc.ArgumentError, match="broadcast shape"):
        cc.map("abs", values, out=cc.zeros(2, dtype=cc.float32, device=device))


def test_differentiates_through_a_namespaced_function(device: cc.Device) -> None:
    values = cc.array([8.0], dtype=cc.float32, device=device, requires_grad=True)

    with cc.Tape() as tape:
        roots = cc.map("cc::Cbrt", values, source='#include "chrono_compute/math/Scalars.slang"')
    tape.backward(roots)

    assert values.grad is not None
    np.testing.assert_allclose(values.grad.numpy(), [1.0 / 12.0], rtol=1e-5)


def test_infers_again_after_an_include_changes(device: cc.Device, tmp_path: pathlib.Path) -> None:
    values = cc.array([2.0], dtype=cc.float32, device=device)
    header = tmp_path / "Scale.slang"

    def scale(result_type: str, mode: cc.KernelMode) -> cc.array:
        header.write_text(f"{result_type} Scale(float x) {{ return {result_type}(x * 3); }}")
        cc.set_kernel_mode(mode)
        return cc.map(
            "Scale", values, source='#include "Scale.slang"', include_directories=[tmp_path]
        )

    try:
        assert scale("float", cc.KernelMode.RELEASE).dtype == cc.float32
        assert scale("int", cc.KernelMode.DEBUG).dtype == cc.int32
    finally:
        cc.set_kernel_mode(cc.KernelMode.RELEASE)
