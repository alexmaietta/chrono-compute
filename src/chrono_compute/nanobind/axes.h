// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstdint>

#include <nanobind/nanobind.h>

#include "chrono_compute/tensor/tensor.h"

namespace nanobind::detail {

template <> struct type_caster<chrono_compute::tensor::Axes> {
    NB_TYPE_CASTER(chrono_compute::tensor::Axes,
                   io_name("collections.abc.Sequence[int]", "tuple[int, ...]"))

    bool from_python(handle source, uint8_t flags, cleanup_list* cleanup) noexcept {
        if (PyUnicode_Check(source.ptr()) || !PySequence_Check(source.ptr())) {
            return false;
        }
        const Py_ssize_t count = PySequence_Size(source.ptr());
        if (count < 0 || size_t(count) > chrono_compute::tensor::kMaxAxes) {
            PyErr_Clear();
            return false;
        }

        value = {};
        for (Py_ssize_t axis = 0; axis < count; ++axis) {
            const object item = steal(PySequence_GetItem(source.ptr(), axis));
            make_caster<int64_t> caster;
            if (!item.is_valid() || !caster.from_python(item, flags, cleanup)) {
                PyErr_Clear();
                return false;
            }
            value.push_back(caster.value);
        }
        return true;
    }

    static handle from_cpp(const chrono_compute::tensor::Axes& axes, rv_policy,
                           cleanup_list*) noexcept {
        PyObject* tuple = PyTuple_New(Py_ssize_t(axes.size()));
        if (tuple == nullptr) {
            return {};
        }
        for (size_t axis = 0; axis < axes.size(); ++axis) {
            PyObject* size = PyLong_FromLongLong(axes[axis]);
            if (size == nullptr || PyTuple_SetItem(tuple, Py_ssize_t(axis), size) != 0) {
                Py_DECREF(tuple);
                return {};
            }
        }
        return tuple;
    }
};

} // namespace nanobind::detail
