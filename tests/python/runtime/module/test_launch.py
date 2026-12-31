# SPDX-License-Identifier: BSD-3-Clause
import numpy as np
import pytest

import chrono_compute as cc

KERNELS = """
#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/runtime/types/Transform.h"

[shader("compute")]
[numthreads(64, 1, 1)]
void Scale(uniform ArrayView<float> values, uniform float factor, uint3 thread: SV_DispatchThreadID)
{
    int i = int(thread.x);
    if (i >= values.shape[0])
        return;
    values[i] = factor * values[i];
}

[shader("compute")]
[numthreads(64, 1, 1)]
void Move(uniform ArrayView<Vec3> points,
          uniform DevicePointer<uint> count,
          uniform Transform pose,
          uint3 thread: SV_DispatchThreadID)
{
    int i = int(thread.x);
    if (i == 0)
        *count = uint(points.shape[0]);
    if (i >= points.shape[0])
        return;
    points[i] = TransformPoint(pose, points[i]);
}

[shader("compute")]
[numthreads(4, 1, 1)]
void CountUpTo(uniform ArrayView<int> values, uniform ArrayView<int> count, uint3 thread: SV_DispatchThreadID)
{
    int i = int(thread.x);
    if (i < min(count[0], values.shape[0]))
        values[i] = i + 1;
}
"""


@pytest.fixture(scope="module")
def module() -> cc.Module:
    return cc.Module(KERNELS)


def test_runs_a_kernel_on_arrays_and_values(module: cc.Module, device: cc.Device) -> None:
    values = cc.array([1.0, -2.0, 3.0], dtype=cc.float32, device=device)

    cc.launch(module.get_kernel("Scale"), 3, inputs=[values, 2])

    assert values.list() == [2.0, -4.0, 6.0]


def test_passes_pointers_and_math_values(module: cc.Module, device: cc.Device) -> None:
    points = cc.array([[1, 0, 0], [0, 1, 0]], dtype=cc.vec3, device=device)
    count = cc.zeros(1, dtype=cc.uint32, device=device)
    shift = (0, 0, 5, 0, 0, 0, 1)

    cc.launch(module.get_kernel("Move"), (2,), inputs=[points, count, shift], stream=device.stream)

    assert count.list() == [2]
    np.testing.assert_array_equal(points.numpy(), [[1, 0, 5], [0, 1, 5]])


def test_rejects_arguments_of_another_type(module: cc.Module, device: cc.Device) -> None:
    scale = module.get_kernel("Scale")

    with pytest.raises(cc.ArgumentError):
        cc.launch(scale, 3, inputs=[cc.zeros(3, dtype=cc.int32, device=device), 2.0])
    with pytest.raises(cc.ArgumentError):
        cc.launch(scale, 3, inputs=[cc.zeros(3, device=device), (1.0, 2.0)])
    with pytest.raises(cc.ArgumentError):
        cc.launch(scale, 3, inputs=[[1.0, 2.0, 3.0], 2.0])
    with pytest.raises(cc.ArgumentError):
        cc.launch(scale, 3, inputs=[cc.zeros(3, device=device)])


GENERIC_SCALE = """
#include "chrono_compute/runtime/types/ArrayView.h"

[shader("compute")]
[numthreads(64, 1, 1)]
void Scale<T : IArithmetic>(uniform ArrayView<T> values, uniform T factor, uint3 thread: SV_DispatchThreadID)
{
    int i = int(thread.x);
    if (i < values.shape[0])
        values[i] = values[i] * factor;
}
"""


def test_specializes_generic_kernels_for_the_arrays_they_are_given(device: cc.Device) -> None:
    scale = cc.Module(GENERIC_SCALE).get_kernel("Scale")
    doubles = cc.array([1.5, -2.0], dtype=cc.float64, device=device)
    integers = cc.array([3, -4], dtype=cc.int32, device=device)

    cc.launch(scale, 2, inputs=[doubles, 2.0])
    cc.launch(scale, 2, inputs=[integers, 3])

    assert doubles.list() == [3.0, -4.0]
    assert integers.list() == [9, -12]
    with pytest.raises(
        cc.ArgumentError,
        match="infer their type arguments from arrays, textures, numbers and structs",
    ):
        cc.launch(scale, 2, inputs=[integers, "three"])


def test_launches_as_many_items_as_an_array_counts(module: cc.Module, device: cc.Device) -> None:
    values = cc.zeros(6, dtype=cc.int32, device=device)
    count = cc.array([5], dtype=cc.int32, device=device)

    cc.launch(module.get_kernel("CountUpTo"), 6, inputs=[values, count], count=count)

    assert values.list() == [1, 2, 3, 4, 5, 0]


def test_launches_independent_kernels_together(module: cc.Module, device: cc.Device) -> None:
    scale = module.get_kernel("Scale")
    first = cc.array([1.0, 2.0], dtype=cc.float32, device=device)
    second = cc.array([3.0], dtype=cc.float32, device=device)

    cc.launch_together(
        [cc.KernelLaunch(scale, 2, [first, 2]), cc.KernelLaunch(scale, 1, [second, 3])]
    )

    assert first.list() == [2.0, 4.0]
    assert second.list() == [9.0]
