// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/memory/buffer.h"

#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>

#include "bindings.h"
#include "chrono_compute/device/device.h"
#include "chrono_compute/nanobind/casters.h"

namespace chrono_compute::python {

using namespace nb::literals;

void BindDeviceBuffer(nb::module_& module) {
    nb::enum_<device::MemoryType>(module, "MemoryType")
        .value("DEVICE", device::MemoryType::Device)
        .value("UPLOAD", device::MemoryType::Upload)
        .value("READBACK", device::MemoryType::Readback)
        .value("SHARED", device::MemoryType::Shared);

    nb::class_<device::BufferDesc>(module, "BufferDesc")
        .def(nb::init<>())
        .def(
            "__init__",
            [](device::BufferDesc* desc, uint64_t bytes, device::MemoryType memory,
               std::string label, bool exportable) {
                new (desc) device::BufferDesc{bytes, memory, std::move(label), exportable};
            },
            "bytes"_a, "memory"_a = device::MemoryType::Device, "label"_a = "",
            "exportable"_a = false)
        .def_rw("bytes", &device::BufferDesc::bytes)
        .def_rw("memory", &device::BufferDesc::memory)
        .def_rw("label", &device::BufferDesc::label)
        .def_rw("exportable", &device::BufferDesc::exportable);

    nb::class_<device::MemoryStats>(module, "MemoryStats")
        .def(nb::init<>())
        .def_rw("allocated_bytes", &device::MemoryStats::allocatedBytes)
        .def_rw("peak_bytes", &device::MemoryStats::peakBytes)
        .def_rw("allocations", &device::MemoryStats::allocations)
        .def_rw("reserved_bytes", &device::MemoryStats::reservedBytes);

    nb::class_<device::Buffer>(module, "Buffer")
        .def("get_device",
             [](const device::Buffer& buffer) {
                 return device::Ref<device::Device>(&buffer.GetDevice());
             })
        .def_prop_ro("bytes", &device::Buffer::Bytes)
        .def_prop_ro("memory", &device::Buffer::Memory)
        .def_prop_ro("label", &device::Buffer::Label)
        .def_prop_ro("address", &device::Buffer::Address)
        .def("host_view", &device::Buffer::HostView, nb::keep_alive<0, 1>())
        .def("slice", &device::Buffer::Slice, "offset"_a, "bytes"_a)
        .def("all", &device::Buffer::All)
        .def("export", &device::Buffer::Export);

    nb::class_<device::BufferRange>(module, "BufferRange")
        .def(nb::init<device::Ref<device::Buffer>, uint64_t, uint64_t>(), "buffer"_a, "offset"_a,
             "bytes"_a)
        .def("get_buffer",
             [](const device::BufferRange& range) {
                 return device::Ref<device::Buffer>(&range.GetBuffer());
             })
        .def_prop_ro("offset", &device::BufferRange::Offset)
        .def_prop_ro("bytes", &device::BufferRange::Bytes)
        .def_prop_ro("address", &device::BufferRange::Address)
        .def("host_view", &device::BufferRange::HostView, nb::keep_alive<0, 1>())
        .def("slice", &device::BufferRange::Slice, "offset"_a, "bytes"_a)
        .def("precedes", &device::BufferRange::Precedes, "next"_a)
        .def("join", &device::BufferRange::Join, "next"_a);
}

} // namespace chrono_compute::python
