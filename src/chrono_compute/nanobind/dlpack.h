// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstdint>

#include <dlpack/dlpack.h>
#include <nanobind/nanobind.h>

namespace nanobind::detail {

template <> struct type_caster<DLDevice> {
    NB_TYPE_CASTER(DLDevice, const_name("tuple[int, int]"))

    bool from_python(handle source, uint8_t flags, cleanup_list* cleanup) noexcept {
        if (!PyTuple_Check(source.ptr()) || PyTuple_Size(source.ptr()) != 2) {
            return false;
        }
        make_caster<int32_t> type;
        make_caster<int32_t> ordinal;
        if (!type.from_python(PyTuple_GetItem(source.ptr(), 0), flags, cleanup) ||
            !ordinal.from_python(PyTuple_GetItem(source.ptr(), 1), flags, cleanup)) {
            PyErr_Clear();
            return false;
        }
        value = {static_cast<DLDeviceType>(type.value), ordinal.value};
        return true;
    }

    static handle from_cpp(const DLDevice& device, rv_policy, cleanup_list*) noexcept {
        return Py_BuildValue("(ii)", int(device.device_type), int(device.device_id));
    }
};

} // namespace nanobind::detail
