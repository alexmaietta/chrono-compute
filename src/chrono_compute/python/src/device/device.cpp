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
    BindDeviceTexture(module);
    BindDeviceInterop(module);
    BindDeviceAccess(module);
    BindDeviceQueue(module);
    BindDeviceClass(module);
    BindDeviceRuntime(module);
    BindDeviceNative(module);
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

    const nb::class_<device::Adoption> adoptionClass(module, "Adoption");

    nb::class_<device::DeviceDesc>(module, "DeviceDesc")
        .def(nb::init<>())
        .def_rw("backend", &device::DeviceDesc::backend)
        .def_rw("adapter", &device::DeviceDesc::adapter)
        .def_rw("required", &device::DeviceDesc::required)
        .def_rw("withheld", &device::DeviceDesc::withheld)
        .def_rw("determinism", &device::DeviceDesc::determinism)
        .def_prop_rw(
            "adoption",
            [](const device::DeviceDesc& desc) {
                return std::const_pointer_cast<device::Adoption>(desc.adoption);
            },
            [](device::DeviceDesc& desc, std::shared_ptr<device::Adoption> adoption) {
                desc.adoption = std::move(adoption);
            },
            nb::arg("adoption").none());

    nb::enum_<device::QueuePriority>(module, "QueuePriority")
        .value("LOW", device::QueuePriority::Low)
        .value("NORMAL", device::QueuePriority::Normal)
        .value("HIGH", device::QueuePriority::High);

    nb::class_<device::QueueDesc>(module, "QueueDesc")
        .def(nb::init<>())
        .def(
            "__init__",
            [](device::QueueDesc* desc, device::QueueKind kind, device::QueuePriority priority,
               bool timing) { new (desc) device::QueueDesc{kind, priority, timing}; },
            "kind"_a, "priority"_a = device::QueuePriority::Normal, "timing"_a = false)
        .def_rw("kind", &device::QueueDesc::kind)
        .def_rw("priority", &device::QueueDesc::priority)
        .def_rw("timing", &device::QueueDesc::timing);

    nb::class_<device::HeapBudget>(module, "HeapBudget")
        .def(nb::init<>())
        .def_rw("used_bytes", &device::HeapBudget::usedBytes)
        .def_rw("budget_bytes", &device::HeapBudget::budgetBytes)
        .def_rw("device_local", &device::HeapBudget::deviceLocal);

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
            [](Device& device, const device::QueueDesc& desc) {
                return device.CreateQueue(desc).shared_from_this();
            },
            "desc"_a = device::QueueDesc{}, nb::keep_alive<0, 1>())
        .def(
            "adopt_stream",
            [](Device& device, int64_t stream) {
                return device.AdoptStream(stream).shared_from_this();
            },
            "stream"_a, nb::keep_alive<0, 1>())
        .def("import_buffer", &Device::ImportBuffer, "memory"_a, "label"_a = "")
        .def("create_texture", &Device::CreateTexture, "desc"_a)
        .def("import_texture", &Device::ImportTexture, "memory"_a, "desc"_a)
        .def("create_sampler", &Device::CreateSampler, "desc"_a)
        .def("supports", &Device::Supports, "format"_a, "usage"_a)
        .def("create_timeline", &Device::CreateTimeline, "desc"_a = device::TimelineDesc{})
        .def("import_timeline", &Device::ImportTimeline, "timeline"_a)
        .def("flush", &Device::Flush)
        .def("synchronize", &Device::Synchronize, nb::call_guard<nb::gil_scoped_release>())
        .def("memory_usage", &Device::MemoryUsage)
        .def("memory_budget", &Device::MemoryBudget)
        .def("traffic", &Device::Traffic);
}

} // namespace

} // namespace chrono_compute::python
