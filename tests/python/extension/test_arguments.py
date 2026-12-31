# SPDX-License-Identifier: BSD-3-Clause
from types import SimpleNamespace

import chrono_compute_test_extension as extension
import numpy as np
import pytest

import chrono_compute as cc


def test_chooses_the_given_stream_or_the_device_stream(device: cc.Device) -> None:
    stream = cc.Stream(device)

    assert extension.choose_stream(stream=stream) == stream
    assert extension.choose_stream(device=device) == device.stream
    assert extension.choose_stream() == cc.get_device().stream


def test_takes_devices_by_name(device: cc.Device) -> None:
    assert extension.choose_stream(device=device.alias) == device.stream


def test_takes_dtypes_as_classes_or_data_types() -> None:
    assert extension.find_dtype_class(cc.DataType(cc.mat33d)) is cc.mat33d


def test_shares_arrays_and_tensors_of_other_libraries(cuda_device: cc.Device) -> None:
    values = cc.array([1.0, 2.0], dtype=cc.float32, device=cuda_device)
    tensor = SimpleNamespace(
        __dlpack_device__=values.__dlpack_device__, __dlpack__=values.__dlpack__
    )

    extension.import_floats(tensor).fill(5.0)

    assert values.list() == [5.0, 5.0]
    assert extension.import_floats(values).ptr == values.ptr


def test_refuses_host_values_where_it_needs_a_device_array() -> None:
    with pytest.raises(cc.ArgumentError, match="host values"):
        extension.import_floats(np.zeros(2, dtype=np.float32))
