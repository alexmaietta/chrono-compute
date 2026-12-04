// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/device.h"

#include <memory>
#include <string>
#include <utility>

#include <nanobind/stl/optional.h>
#include <nanobind/stl/shared_ptr.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/vector.h>

#include "../bindings.h"
#include "bindings.h"
#include "chrono_compute/nanobind/casters.h"

namespace chrono_compute::python {

using namespace nb::literals;

namespace {

void BindDeviceClass(nb::module_& module);

} // namespace

void BindDevice(nb::module_& module) {
    BindDeviceEntryPoint(module);
    BindDeviceGraph(module);
    BindDeviceAdapter(module);
    BindDeviceBuffer(module);
    BindDeviceLaunch(module);
    BindDeviceOperation(module);
    BindDeviceQueue(module);
    BindDeviceClass(module);
    BindDeviceRuntime(module);
}

PythonMemory HoldPythonMemory(const nb::object& memory) {
    auto view = std::make_unique<Py_buffer>();
    if (PyObject_GetBuffer(memory.ptr(), view.get(), PyBUF_WRITABLE) != 0) {
        throw nb::python_error();
    }

    const util::Span<std::byte> bytes{static_cast<std::byte*>(view->buf),
                                      static_cast<size_t>(view->len)};
    std::shared_ptr<Py_buffer> keep(view.release(), [](Py_buffer* released) {
        const nb::gil_scoped_acquire acquire;
        PyBuffer_Release(released);
        delete released;
    });
    return {bytes, std::move(keep)};
}

device::Ref<device::Buffer> BorrowPythonMemory(device::Device& device, const nb::object& memory,
                                               std::string label) {
    PythonMemory held = HoldPythonMemory(memory);
    return device.Borrow(held.bytes, std::move(held.keep), std::move(label));
}

namespace {

void BindDeviceClass(nb::module_& module) {
    using device::Device;

    nb::class_<device::DeviceDesc>(module, "DeviceDesc")
        .def(nb::init<>())
        .def_rw("backend", &device::DeviceDesc::backend)
        .def_rw("adapter", &device::DeviceDesc::adapter)
        .def_rw("required", &device::DeviceDesc::required)
        .def_rw("withheld", &device::DeviceDesc::withheld)
        .def_rw("determinism", &device::DeviceDesc::determinism);

    module.def("enumerate_adapters", &device::EnumerateAdapters, "backend"_a = nb::none());

    nb::class_<Device>(module, "Device")
        .def_static("create", &Device::Create, "desc"_a = device::DeviceDesc{})
        .def_static("get", &Device::Get, "backend"_a = nb::none(), "adapter"_a = "")
        .def_prop_ro("adapter", &Device::Adapter, nb::rv_policy::reference_internal)
        .def("has", &Device::Has, "feature"_a)
        .def_prop_ro("determinism", &Device::GetDeterminism)
        .def("create_buffer", nb::overload_cast<const device::BufferDesc&>(&Device::CreateBuffer),
             "desc"_a)
        .def("create_buffer",
             nb::overload_cast<util::Span<const std::byte>, std::string>(&Device::CreateBuffer),
             "data"_a, "label"_a = "")
        .def("borrow", &BorrowPythonMemory, "memory"_a, "label"_a = "",
             nb::sig(
                 "def borrow(self, memory: typing_extensions.Buffer, label: str = '') -> Buffer"))
        .def(
            "get_queue",
            [](Device& device, device::QueueKind kind) {
                return device.GetQueue(kind).shared_from_this();
            },
            "kind"_a = device::QueueKind::Compute, nb::keep_alive<0, 1>())
        .def(
            "create_queue",
            [](Device& device, device::QueueKind kind) {
                return device.CreateQueue(kind).shared_from_this();
            },
            "kind"_a = device::QueueKind::Compute, nb::keep_alive<0, 1>())
        .def("flush", &Device::Flush)
        .def("synchronize", &Device::Synchronize, nb::call_guard<nb::gil_scoped_release>())
        .def("memory_usage", &Device::MemoryUsage)
        .def("traffic", &Device::Traffic);
}

} // namespace

} // namespace chrono_compute::python
