// SPDX-License-Identifier: BSD-3-Clause
#include <cstdint>
#include <optional>
#include <string>

#include <fmt/format.h>
#include <nanobind/stl/optional.h>

#include "bindings.h"
#include "chrono_compute/tensor/operations.h"

namespace chrono_compute::python {

using namespace nb::literals;

namespace {

using tensor::Tensor;

bool IsAxisIndex(const nb::handle& item) {
    return !PyBool_Check(item.ptr()) && PyIndex_Check(item.ptr()) != 0;
}

bool ConsumesAxis(const nb::handle& item) {
    return IsAxisIndex(item) || PySlice_Check(item.ptr());
}

nb::tuple SplitKey(const nb::handle& key) {
    return PyTuple_Check(key.ptr()) ? nb::borrow<nb::tuple>(key) : nb::make_tuple(key);
}

size_t CountConsumedAxes(const nb::tuple& items) {
    size_t consumed = 0;
    size_t ellipses = 0;
    for (const nb::handle item : items) {
        consumed += ConsumesAxis(item) ? 1 : 0;
        ellipses += item.is(nb::ellipsis()) ? 1 : 0;
    }
    if (ellipses > 1) {
        throw nb::index_error("a tensor index holds at most one ...");
    }
    return consumed;
}

struct IndexedAxis {
    size_t view = 0;
    size_t source = 0;
};

Tensor SelectIndex(const Tensor& tensor, IndexedAxis axis, const nb::handle& item) {
    const Py_ssize_t requested = PyNumber_AsSsize_t(item.ptr(), PyExc_IndexError);
    if (requested == -1 && PyErr_Occurred() != nullptr) {
        throw nb::python_error();
    }
    const int64_t size = tensor.Shape()[axis.view];
    const int64_t index = requested < 0 ? requested + size : requested;
    if (index < 0 || index >= size) {
        throw nb::index_error(fmt::format("index {} is out of range for axis {} of size {}",
                                          requested, axis.source, size)
                                  .c_str());
    }
    return tensor.Select(axis.view, index);
}

Tensor SliceAxis(const Tensor& tensor, size_t axis, const nb::handle& item) {
    Py_ssize_t start = 0;
    Py_ssize_t stop = 0;
    Py_ssize_t step = 0;
    if (PySlice_Unpack(item.ptr(), &start, &stop, &step) != 0) {
        throw nb::python_error();
    }
    PySlice_AdjustIndices(Py_ssize_t(tensor.Shape()[axis]), &start, &stop, step);
    const bool empty = step > 0 ? stop < start : stop > start;
    return tensor.Slice(axis, start, empty ? start : stop, step);
}

Tensor InsertAxis(const Tensor& tensor, size_t inserted) {
    tensor::Axes shape;
    for (size_t axis = 0; axis < tensor.Rank(); ++axis) {
        if (axis == inserted) {
            shape.push_back(1);
        }
        shape.push_back(tensor.Shape()[axis]);
    }
    if (inserted == tensor.Rank()) {
        shape.push_back(1);
    }
    return tensor.Reshape(shape);
}

Tensor IndexTensor(const Tensor& tensor, const nb::handle& key) {
    const nb::tuple items = SplitKey(key);
    const size_t consumed = CountConsumedAxes(items);
    if (consumed > tensor.Rank()) {
        throw nb::index_error(
            fmt::format("{} indices for a rank-{} tensor", consumed, tensor.Rank()).c_str());
    }

    Tensor result = tensor;
    IndexedAxis axis;
    for (const nb::handle item : items) {
        if (item.is(nb::ellipsis())) {
            axis.view += tensor.Rank() - consumed;
            axis.source += tensor.Rank() - consumed;
        } else if (item.is_none()) {
            result = InsertAxis(result, axis.view++);
        } else if (IsAxisIndex(item)) {
            result = SelectIndex(result, axis, item);
            ++axis.source;
        } else if (PySlice_Check(item.ptr())) {
            result = SliceAxis(result, axis.view++, item);
            ++axis.source;
        } else {
            throw nb::type_error(fmt::format("a tensor index is an int, a slice, ... or None, "
                                             "not {}",
                                             nb::type_name(item.type()).c_str())
                                     .c_str());
        }
    }
    return result;
}

void ConvertInto(const Tensor& destination, const Tensor& source) {
    const bool sameShape = source.Shape() == destination.Shape();
    tensor::Convert(destination, sameShape ? source : source.Broadcast(destination.Shape()));
}

void AssignTensor(const Tensor& tensor, const nb::handle& key, const nb::handle& value) {
    const Tensor view = IndexTensor(tensor, key);
    const bool number =
        PyBool_Check(value.ptr()) || PyLong_Check(value.ptr()) || PyFloat_Check(value.ptr());
    if (nb::isinstance<Tensor>(value)) {
        ConvertInto(view, nb::cast<const Tensor&>(value));
    } else if (number) {
        FillPythonNumber(view, value);
    } else if (PyObject_CheckBuffer(value.ptr()) != 0) {
        ConvertInto(view, UploadPythonBuffer(view.GetDevice(), value));
    } else {
        throw nb::type_error(fmt::format("a tensor takes a Tensor, a number or a buffer, not {}",
                                         nb::type_name(value.type()).c_str())
                                 .c_str());
    }
}

nb::object ToArray(const Tensor& tensor, const nb::handle& dtype, std::optional<bool> copy) {
    const nb::module_ numpy = nb::module_::import_("numpy");
    const nb::object array = numpy.attr("from_dlpack")(nb::cast(tensor));
    const bool converts =
        !dtype.is_none() && !array.attr("dtype").equal(numpy.attr("dtype")(dtype));
    const bool copyForbidden = copy.has_value() && !*copy;
    if (converts && copyForbidden) {
        throw nb::value_error("a tensor changes dtype only by copying, so pass copy=None or True");
    }
    if (converts) {
        return array.attr("astype")(dtype);
    }
    return copy.value_or(false) ? array.attr("copy")() : array;
}

nb::object CreateIndexType() {
    const nb::module_ builtins = nb::module_::import_("builtins");
    const nb::object unionType = nb::module_::import_("typing").attr("Union");
    const nb::object axisIndex =
        unionType[nb::make_tuple(builtins.attr("int"), builtins.attr("slice"),
                                 nb::module_::import_("types").attr("EllipsisType"), nb::none())];
    return unionType[nb::make_tuple(
        axisIndex, builtins.attr("tuple")[nb::make_tuple(axisIndex, nb::ellipsis())])];
}

} // namespace

void BindTensorProtocols(nb::module_& module, nb::class_<Tensor>& tensorClass) {
    module.attr("Index") = CreateIndexType();

    tensorClass
        .def("__getitem__", &IndexTensor, "key"_a,
             nb::sig("def __getitem__(self, key: chrono_compute.tensor.Index) -> Tensor"))
        .def("__setitem__", &AssignTensor, "key"_a, "value"_a,
             nb::sig("def __setitem__(self, key: chrono_compute.tensor.Index, value: Tensor | bool "
                     "| int | float | typing_extensions.Buffer) -> None"))
        .def("__array__", &ToArray, "dtype"_a = nb::none(), "copy"_a = nb::none(),
             nb::sig("def __array__(self, dtype: object = None, copy: bool | None = None) -> "
                     "numpy.ndarray"));
}

} // namespace chrono_compute::python
