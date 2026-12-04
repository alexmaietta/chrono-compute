// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/tensor/creation.h"

#include <string>
#include <utility>

#include <nanobind/stl/string.h>

#include "../device/bindings.h"
#include "bindings.h"
#include "chrono_compute/device/runtime.h"
#include "chrono_compute/nanobind/axes.h"
#include "chrono_compute/nanobind/casters.h"

namespace chrono_compute::python {

using namespace nb::literals;

namespace {

template <class Shape>
tensor::Tensor BorrowPythonTensor(device::Device& device, tensor::DType type,
                                  const nb::object& memory, Shape shape) {
    PythonMemory held = HoldPythonMemory(memory);
    return tensor::Borrow(device, type, held.bytes, std::move(shape), std::move(held.keep));
}

template <class Shape>
tensor::Tensor BorrowOnCurrentDevice(tensor::DType type, const nb::object& memory, Shape shape) {
    return BorrowPythonTensor(device::CurrentDevice(), type, memory, std::move(shape));
}

} // namespace

void BindTensorCreation(nb::module_& module) {
    using tensor::Axes;
    using tensor::DType;

    module.def("zeros",
               nb::overload_cast<device::Device&, DType, Axes, std::string>(&tensor::Zeros),
               "device"_a, "dtype"_a, "shape"_a, "label"_a = "");
    module.def("zeros", nb::overload_cast<DType, Axes, std::string>(&tensor::Zeros), "dtype"_a,
               "shape"_a, "label"_a = "");
    module.def("zeros_like", &tensor::ZerosLike, "tensor"_a, "label"_a = "");
    using FromHostOnDevice =
        tensor::Tensor (*)(device::Device&, DType, util::Span<const std::byte>, Axes, std::string);
    using FromHostOnCurrentDevice =
        tensor::Tensor (*)(DType, util::Span<const std::byte>, Axes, std::string);
    module.def("from_host", static_cast<FromHostOnDevice>(&tensor::FromHost), "device"_a, "dtype"_a,
               "data"_a, "shape"_a, "label"_a = "");
    module.def("from_host", static_cast<FromHostOnCurrentDevice>(&tensor::FromHost), "dtype"_a,
               "data"_a, "shape"_a, "label"_a = "");
    module.def("borrow", &BorrowPythonTensor<Axes>, "device"_a, "dtype"_a, "memory"_a, "shape"_a,
               nb::sig("def borrow(device: chrono_compute.device.Device, dtype: DType, memory: "
                       "collections.abc.Buffer, shape: collections.abc.Sequence[int]) -> Tensor"));
    module.def("borrow", &BorrowPythonTensor<tensor::Layout>, "device"_a, "dtype"_a, "memory"_a,
               "layout"_a,
               nb::sig("def borrow(device: chrono_compute.device.Device, dtype: DType, memory: "
                       "collections.abc.Buffer, layout: Layout) -> Tensor"));
    module.def("borrow", &BorrowOnCurrentDevice<Axes>, "dtype"_a, "memory"_a, "shape"_a,
               nb::sig("def borrow(dtype: DType, memory: collections.abc.Buffer, shape: "
                       "collections.abc.Sequence[int]) -> Tensor"));
    module.def("borrow", &BorrowOnCurrentDevice<tensor::Layout>, "dtype"_a, "memory"_a, "layout"_a,
               nb::sig("def borrow(dtype: DType, memory: collections.abc.Buffer, layout: Layout) "
                       "-> Tensor"));
}

} // namespace chrono_compute::python
