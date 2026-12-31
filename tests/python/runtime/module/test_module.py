# SPDX-License-Identifier: BSD-3-Clause
from collections.abc import Iterator

import pytest

import chrono_compute as cc

EVERY_PARAMETER_KIND = """
#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/runtime/types/Transform.h"

[shader("compute")]
[numthreads(8, 4, 2)]
void Inspect(uniform ArrayView<Vec3, 2> points,
             uniform DevicePointer<uint> counter,
             uniform Transform pose,
             uniform float scale,
             uint3 thread: SV_DispatchThreadID)
{
}
"""


def test_reflects_kernels_and_their_parameters() -> None:
    kernel = cc.Module(EVERY_PARAMETER_KIND).get_kernel("Inspect")
    names = [parameter.name for parameter in kernel.parameters]

    assert kernel.name == "Inspect"
    assert kernel.block_shape == (8, 4, 2)
    assert names == ["points", "counter", "pose", "scale"]
    assert kernel.parameters[0].type == cc.ParameterType(cc.ParameterKind.ARRAY, cc.vec3, 2)
    assert kernel.parameters[1].type == cc.ParameterType(cc.ParameterKind.POINTER, cc.uint32)
    assert kernel.parameters[2].type.name == "transform"
    assert kernel.parameters[3].offset == 60


def test_rejects_unknown_kernel_names() -> None:
    with pytest.raises(cc.ArgumentError):
        cc.Module(EVERY_PARAMETER_KIND).get_kernel("Missing")


def test_reports_slang_diagnostics() -> None:
    with pytest.raises(cc.ArgumentError, match="module.slang"):
        cc.Module("void Broken( {")


SHIFT_RIGHT = """
#include "chrono_compute/runtime/types/ArrayView.h"

[shader("compute")]
[numthreads(64, 1, 1)]
void ShiftRight(uniform ArrayView<int> values, uint3 thread: SV_DispatchThreadID)
{
    int i = int(thread.x);
    if (i < Length(values))
        values[i + 1] = 7;
}
"""


@pytest.fixture
def debug_mode() -> Iterator[None]:
    cc.set_kernel_mode(cc.KernelMode.DEBUG)
    yield
    cc.set_kernel_mode(cc.KernelMode.RELEASE)


@pytest.mark.usefixtures("debug_mode")
def test_reports_stray_indices_in_debug_mode(device: cc.Device) -> None:
    values = cc.array([0, 1, 2, 3], dtype=cc.int32, device=device)

    assert cc.get_kernel_mode() == cc.KernelMode.DEBUG
    cc.launch(cc.Module(SHIFT_RIGHT).get_kernel("ShiftRight"), 3, inputs=[values[:3]])

    with pytest.raises(cc.IndexError, match="ShiftRight indexed axis 0 at 3"):
        device.synchronize()
    assert values.list() == [0, 7, 7, 3]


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


def test_specializes_generic_kernels_by_name() -> None:
    scale = cc.Module(GENERIC_SCALE).get_kernel("Scale")
    doubles = scale.specialize(["double"])

    assert scale.is_generic
    assert scale.type_parameters == ["T"]
    assert not doubles.is_generic
    assert doubles.parameters[1].type == cc.ParameterType(cc.ParameterKind.VALUE, cc.float64)
    with pytest.raises(cc.ArgumentError, match="specialize it to learn the layout"):
        _ = scale.parameters


def test_infers_type_arguments_like_warp_overloads() -> None:
    scale = cc.Module(GENERIC_SCALE).get_kernel("Scale")
    halves = cc.ParameterType(cc.ParameterKind.ARRAY, cc.float16, 1)
    floats = cc.ParameterType(cc.ParameterKind.VALUE, cc.float32)

    assert scale.infer_type_arguments([halves, floats]) == ["half"]
    assert scale.infer_type_arguments(
        [cc.ParameterType(cc.ParameterKind.ARRAY, cc.int32, 1), floats]
    ) == ["int"]


def test_compiles_with_an_added_header() -> None:
    cc.add_kernel_header("added_library/Size.slang", "static const int added_size = 4;")

    module = cc.Module("""
#include "added_library/Size.slang"

[shader("compute")]
[numthreads(added_size, 1, 1)]
void Empty()
{
}
""")

    assert module.get_kernel("Empty").block_shape == (4, 1, 1)
