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

template <> struct type_caster<DLDataType> {
    NB_TYPE_CASTER(DLDataType, const_name("tuple[int, int, int]"))

    bool from_python(handle source, uint8_t flags, cleanup_list* cleanup) noexcept {
        if (!PyTuple_Check(source.ptr()) || PyTuple_Size(source.ptr()) != 3) {
            return false;
        }
        make_caster<uint8_t> code;
        make_caster<uint8_t> bits;
        make_caster<uint16_t> lanes;
        if (!code.from_python(PyTuple_GetItem(source.ptr(), 0), flags, cleanup) ||
            !bits.from_python(PyTuple_GetItem(source.ptr(), 1), flags, cleanup) ||
            !lanes.from_python(PyTuple_GetItem(source.ptr(), 2), flags, cleanup)) {
            PyErr_Clear();
            return false;
        }
        value = {code.value, bits.value, lanes.value};
        return true;
    }

    static handle from_cpp(const DLDataType& type, rv_policy, cleanup_list*) noexcept {
        return Py_BuildValue("(iii)", int(type.code), int(type.bits), int(type.lanes));
    }
};

} // namespace nanobind::detail
