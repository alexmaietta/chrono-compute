// SPDX-License-Identifier: BSD-3-Clause

#include <cstddef>
#include <optional>
#include <string>
#include <utility>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "bindings.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Buffer.h"
#include "chrono_compute/runtime/device/MemoryReport.h"
#include "chrono_compute/runtime/device/Readback.h"

namespace nb = nanobind;
using namespace nb::literals;

namespace chrono_compute::python {

namespace {

struct MemoryLabelScope {
    std::string label;
    std::optional<ScopedMemoryLabel> scope;
};

void BindReadback(nb::module_& module)
{
    nb::class_<Readback>(module, "Readback")
        .def_prop_ro("size", &Readback::GetSize)
        .def_prop_ro("is_complete", &Readback::IsComplete)
        .def("synchronize", &Readback::Synchronize, nb::call_guard<nb::gil_scoped_release>())
        .def("read", [](const Readback& readback) {
            std::string data(readback.GetSize(), '\0');
            {
                const nb::gil_scoped_release unlocked;
                readback.Read(0, data.data(), data.size());
            }
            return nb::bytes(data.data(), data.size());
        });
}

void BindBuffer(nb::module_& module)
{
    nb::class_<Buffer>(module, "Buffer")
        .def(nb::init<const DeviceArgument&, size_t>(), "device"_a, "size"_a)
        .def_prop_ro("device", [](const Buffer& buffer) { return buffer.GetDevice(); })
        .def_prop_ro("size", &Buffer::GetSize)
        .def_prop_ro("address", &Buffer::GetAddress)
        .def(
            "write",
            [](const Buffer& buffer,
               size_t offset,
               nb::bytes data,
               const std::optional<Stream>& stream) {
                buffer.Write(
                    offset, data.c_str(), data.size(), ChooseStream(stream, buffer.GetDevice())
                );
            },
            "offset"_a,
            "data"_a,
            "stream"_a = nb::none()
        )
        .def(
            "read",
            [](const Buffer& buffer,
               size_t offset,
               size_t size,
               const std::optional<Stream>& stream) {
                std::string data(size, '\0');
                const Stream chosen = ChooseStream(stream, buffer.GetDevice());
                {
                    const nb::gil_scoped_release unlocked;
                    buffer.Read(offset, data.data(), size, chosen);
                }
                return nb::bytes(data.data(), size);
            },
            "offset"_a,
            "size"_a,
            "stream"_a = nb::none()
        )
        .def(
            "read_async",
            [](const Buffer& buffer,
               size_t offset,
               size_t size,
               const std::optional<Stream>& stream) {
                return buffer.ReadAsync(offset, size, ChooseStream(stream, buffer.GetDevice()));
            },
            "offset"_a,
            "size"_a,
            "stream"_a = nb::none()
        )
        .def(
            "fill",
            [](const Buffer& buffer,
               size_t offset,
               size_t size,
               nb::bytes value,
               const std::optional<Stream>& stream) {
                buffer.Fill(
                    offset,
                    size,
                    value.c_str(),
                    value.size(),
                    ChooseStream(stream, buffer.GetDevice())
                );
            },
            "offset"_a,
            "size"_a,
            "value"_a,
            "stream"_a = nb::none()
        )
        .def(
            "copy_from",
            [](const Buffer& buffer,
               const Buffer& source,
               size_t source_offset,
               size_t offset,
               size_t size,
               const std::optional<Stream>& stream) {
                buffer.CopyFrom(
                    source, source_offset, offset, size, ChooseStream(stream, buffer.GetDevice())
                );
            },
            "source"_a,
            "source_offset"_a,
            "offset"_a,
            "size"_a,
            "stream"_a = nb::none()
        );
}

}  // namespace

void BindMemoryReports(nb::module_& module)
{
    nb::class_<MemoryUse>(module, "MemoryUse")
        .def_ro("label", &MemoryUse::label)
        .def_ro("size", &MemoryUse::size)
        .def_ro("peak_size", &MemoryUse::peak_size)
        .def_ro("allocation_count", &MemoryUse::allocation_count);

    nb::class_<MemoryPools>(module, "MemoryPools")
        .def_ro("reserved_size", &MemoryPools::reserved_size)
        .def_ro("allocated_size", &MemoryPools::allocated_size)
        .def_ro("gap_count", &MemoryPools::gap_count)
        .def_ro("largest_gap", &MemoryPools::largest_gap);

    nb::class_<MemoryReport>(module, "MemoryReport")
        .def_ro("device_alias", &MemoryReport::device_alias)
        .def_ro("total_memory", &MemoryReport::total_memory)
        .def_ro("free_memory", &MemoryReport::free_memory)
        .def_ro("used_memory", &MemoryReport::used_memory)
        .def_ro("peak_memory", &MemoryReport::peak_memory)
        .def_ro("memory_budget", &MemoryReport::memory_budget)
        .def_ro("uses", &MemoryReport::uses)
        .def_ro("pools", &MemoryReport::pools)
        .def_ro("internal_memory", &MemoryReport::internal_memory)
        .def_ro("internal_uses", &MemoryReport::internal_uses)
        .def_ro("driver_memory", &MemoryReport::driver_memory)
        .def_ro("driver_uses", &MemoryReport::driver_uses)
        .def("__str__", &MemoryReport::ToString);

    nb::class_<MemoryLabelScope>(module, "ScopedMemoryLabel")
        .def(
            "__init__",
            [](MemoryLabelScope* scope, std::string label) {
                new (scope) MemoryLabelScope{std::move(label), {}};
            },
            "label"_a
        )
        .def(
            "__enter__",
            [](MemoryLabelScope& scope) -> MemoryLabelScope& {
                scope.scope.emplace(scope.label);
                return scope;
            },
            nb::rv_policy::reference
        )
        .def(
            "__exit__",
            [](MemoryLabelScope& scope, nb::handle, nb::handle, nb::handle) {
                scope.scope.reset();
            },
            "exc_type"_a.none(),
            "exc_value"_a.none(),
            "traceback"_a.none()
        );
}

void BindBuffers(nb::module_& module)
{
    BindReadback(module);
    BindBuffer(module);
}

}  // namespace chrono_compute::python
