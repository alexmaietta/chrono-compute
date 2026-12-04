// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/tensor/operations.h"

#include <cstdint>
#include <cstring>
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

using device::CommandQueue;
using tensor::Axes;
using tensor::DType;
using tensor::Tensor;
using Bytes = util::Span<const std::byte>;
using Memory = util::Span<std::byte>;
using QueuedBytes = device::Operation (*)(CommandQueue&, const Tensor&, Bytes);
using CurrentBytes = device::Operation (*)(const Tensor&, Bytes);

template <class T>
device::Operation FillElement(CommandQueue& queue, const Tensor& destination, T value) {
    uint64_t bits = 0;
    std::memcpy(&bits, &value, sizeof(T));
    const uint64_t element =
        tensor::ConvertElement(bits, tensor::TensorElement<T>::type, destination.Type());
    return tensor::Fill(queue, destination,
                        Bytes(reinterpret_cast<const std::byte*>(&element),
                              tensor::DTypeBytes(destination.Type())));
}

device::Operation FillInteger(CommandQueue& queue, const Tensor& destination,
                              const nb::int_& value) {
    int64_t signedValue = 0;
    if (nb::try_cast(value, signedValue)) {
        return FillElement(queue, destination, signedValue);
    }
    return FillElement(queue, destination, nb::cast<uint64_t>(value));
}

template <auto FillValue, class T>
device::Operation FillOnItsQueue(const Tensor& destination, T value) {
    return FillValue(device::SelectQueue(destination.Storage()), destination, value);
}

template <auto FillValue, class T> void BindFillValue(nb::module_& module) {
    module.def("fill", FillValue, "queue"_a, "destination"_a, "value"_a,
               nb::call_policy<KeepQueueAlive>());
    module.def("fill", &FillOnItsQueue<FillValue, T>, "destination"_a, "value"_a,
               nb::call_policy<KeepQueueAlive>());
}

nb::bytes ReadBytes(const Tensor& source) {
    const device::Download download = tensor::ReadAsync(source);
    const Bytes bytes = download.Bytes();
    return nb::bytes(bytes.data(), bytes.size());
}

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

device::Operation FillPythonNumber(const Tensor& destination, const nb::handle& number) {
    CommandQueue& queue = device::SelectQueue(destination.Storage());
    if (PyBool_Check(number.ptr())) {
        return FillElement(queue, destination, number.ptr() == Py_True);
    }
    if (PyLong_Check(number.ptr())) {
        return FillInteger(queue, destination, nb::borrow<nb::int_>(number));
    }
    return FillElement(queue, destination, nb::cast<double>(number));
}

void BindTensorOperations(nb::module_& module) {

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
    module.def(
        "borrow", &BorrowPythonTensor<Axes>, "device"_a, "dtype"_a, "memory"_a, "shape"_a,
        nb::sig("def borrow(device: chrono_compute.device.Device, dtype: DType, memory: "
                "typing_extensions.Buffer, shape: collections.abc.Sequence[int]) -> Tensor"));
    module.def("borrow", &BorrowPythonTensor<tensor::Layout>, "device"_a, "dtype"_a, "memory"_a,
               "layout"_a,
               nb::sig("def borrow(device: chrono_compute.device.Device, dtype: DType, memory: "
                       "typing_extensions.Buffer, layout: Layout) -> Tensor"));
    module.def("borrow", &BorrowOnCurrentDevice<Axes>, "dtype"_a, "memory"_a, "shape"_a,
               nb::sig("def borrow(dtype: DType, memory: typing_extensions.Buffer, shape: "
                       "collections.abc.Sequence[int]) -> Tensor"));
    module.def("borrow", &BorrowOnCurrentDevice<tensor::Layout>, "dtype"_a, "memory"_a, "layout"_a,
               nb::sig("def borrow(dtype: DType, memory: typing_extensions.Buffer, layout: Layout) "
                       "-> Tensor"));

    const auto keepQueue = nb::call_policy<KeepQueueAlive>();

    module.def("write", static_cast<QueuedBytes>(&tensor::Write), "queue"_a, "destination"_a,
               "data"_a, keepQueue);
    module.def("write", static_cast<CurrentBytes>(&tensor::Write), "destination"_a, "data"_a,
               keepQueue);
    module.def("read_async", nb::overload_cast<CommandQueue&, const Tensor&>(&tensor::ReadAsync),
               "queue"_a, "source"_a, keepQueue);
    module.def("read_async", nb::overload_cast<const Tensor&>(&tensor::ReadAsync), "source"_a,
               keepQueue);
    module.def("read_async",
               nb::overload_cast<CommandQueue&, const Tensor&, Memory>(&tensor::ReadAsync),
               "queue"_a, "source"_a, "destination"_a, keepQueue, nb::keep_alive<0, 3>());
    module.def("read_async", nb::overload_cast<const Tensor&, Memory>(&tensor::ReadAsync),
               "source"_a, "destination"_a, keepQueue, nb::keep_alive<0, 2>());
    module.def("read", &ReadBytes, "source"_a);
    module.def("copy",
               nb::overload_cast<CommandQueue&, const Tensor&, const Tensor&>(&tensor::Copy),
               "queue"_a, "destination"_a, "source"_a, keepQueue);
    module.def("copy", nb::overload_cast<const Tensor&, const Tensor&>(&tensor::Copy),
               "destination"_a, "source"_a, keepQueue);
    module.def("fill", static_cast<QueuedBytes>(&tensor::Fill), "queue"_a, "destination"_a,
               "element"_a, keepQueue);
    module.def("fill", static_cast<CurrentBytes>(&tensor::Fill), "destination"_a, "element"_a,
               keepQueue);
    BindFillValue<&FillElement<bool>, bool>(module);
    BindFillValue<&FillInteger, const nb::int_&>(module);
    BindFillValue<&FillElement<double>, double>(module);
    module.def("convert",
               nb::overload_cast<CommandQueue&, const Tensor&, const Tensor&>(&tensor::Convert),
               "queue"_a, "destination"_a, "source"_a, keepQueue);
    module.def("convert", nb::overload_cast<const Tensor&, const Tensor&>(&tensor::Convert),
               "destination"_a, "source"_a, keepQueue);
    module.def("as_type",
               nb::overload_cast<CommandQueue&, const Tensor&, tensor::DType>(&tensor::AsType),
               "queue"_a, "source"_a, "dtype"_a);
    module.def("as_type", nb::overload_cast<const Tensor&, tensor::DType>(&tensor::AsType),
               "source"_a, "dtype"_a);
    module.def("contiguous", nb::overload_cast<CommandQueue&, const Tensor&>(&tensor::Contiguous),
               "queue"_a, "source"_a);
    module.def("contiguous", nb::overload_cast<const Tensor&>(&tensor::Contiguous), "source"_a);
    module.def("clone", nb::overload_cast<CommandQueue&, const Tensor&>(&tensor::Clone), "queue"_a,
               "source"_a);
    module.def("clone", nb::overload_cast<const Tensor&>(&tensor::Clone), "source"_a);
}

} // namespace chrono_compute::python
