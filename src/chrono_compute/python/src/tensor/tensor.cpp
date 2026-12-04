// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/tensor/tensor.h"

#include <string>
#include <utility>
#include <vector>

#include <fmt/format.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "../bindings.h"
#include "bindings.h"
#include "chrono_compute/device/device.h"
#include "chrono_compute/nanobind/axes.h"
#include "chrono_compute/nanobind/casters.h"

namespace chrono_compute::python {

using namespace nb::literals;

void BindTensor(nb::module_& module) {
    BindTensorDType(module);
    BindTensorClass(module);
    BindTensorOperations(module);
    BindTensorDLPack(module);
    BindTensorBuffers(module);
}

void BindTensorClass(nb::module_& module) {
    using tensor::Layout;
    using tensor::Tensor;

    module.attr("MAX_AXES") = tensor::kMaxAxes;

    nb::class_<Layout>(module, "Layout")
        .def(
            "__init__",
            [](Layout* layout, tensor::Axes shape, tensor::Axes strides, int64_t origin) {
                new (layout) Layout{shape, strides, origin};
            },
            "shape"_a, "strides"_a, "origin"_a = 0)
        .def_rw("shape", &Layout::shape)
        .def_rw("strides", &Layout::strides)
        .def_rw("origin", &Layout::origin);

    nb::class_<Tensor> tensorClass(module, "Tensor");
    tensorClass
        .def(nb::init<const device::BufferRange&, tensor::DType, tensor::Axes>(), "storage"_a,
             "dtype"_a, "shape"_a)
        .def(nb::init<const device::BufferRange&, tensor::DType, Layout>(), "storage"_a, "dtype"_a,
             "layout"_a)
        .def_prop_ro("dtype", &Tensor::Type)
        .def_prop_ro("shape", &Tensor::Shape)
        .def_prop_ro("strides", &Tensor::Strides)
        .def_prop_ro("rank", &Tensor::Rank)
        .def_prop_ro("elements", &Tensor::Elements)
        .def_prop_ro("bytes", &Tensor::Bytes)
        .def_prop_ro("address", &Tensor::Address)
        .def("is_contiguous", &Tensor::IsContiguous)
        .def_prop_ro("storage", &Tensor::Storage, nb::rv_policy::copy)
        .def("get_device",
             [](const Tensor& tensor) { return device::Ref<device::Device>(&tensor.GetDevice()); })
        .def("select", &Tensor::Select, "axis"_a, "index"_a)
        .def("slice", &Tensor::Slice, "axis"_a, "begin"_a, "end"_a, "step"_a = 1)
        .def("reshape", &Tensor::Reshape, "shape"_a)
        .def(
            "permute",
            [](const Tensor& tensor, const std::vector<size_t>& order) {
                return tensor.Permute(order);
            },
            "order"_a)
        .def("broadcast", &Tensor::Broadcast, "shape"_a)
        .def("reinterpret", &Tensor::Reinterpret, "dtype"_a)
        .def("require_element",
             static_cast<void (Tensor::*)(tensor::DType, uint32_t) const>(&Tensor::RequireElement),
             "dtype"_a, "lanes"_a)
        .def("__repr__", [](const Tensor& tensor) {
            return fmt::format("Tensor({} {} with strides {})", tensor.Type(), tensor.Shape(),
                               tensor.Strides());
        });
    BindTensorDLPackMethods(tensorClass);
    BindTensorProtocols(module, tensorClass);
}

} // namespace chrono_compute::python
