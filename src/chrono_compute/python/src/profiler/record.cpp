// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/profiler/record.h"

#include <optional>
#include <string_view>

#include <nanobind/stl/string_view.h>

#include "bindings.h"

namespace chrono_compute::python {
namespace {

using namespace nb::literals;

struct PythonScopedZone {
    profiler::ZoneId zone;
    std::optional<profiler::ScopedZone> open;
};

} // namespace

void BindProfilerRecord(nb::module_& module) {
    module.def("set_enabled", &profiler::SetEnabled, "enabled"_a);
    module.def("is_enabled", &profiler::IsEnabled);
    module.def("get_time", &profiler::GetTime);
    module.def("set_thread_name", &profiler::SetThreadName, "name"_a);
    module.def("record_counter",
               nb::overload_cast<profiler::ZoneId, double>(&profiler::RecordCounter), "id"_a,
               "value"_a);
    module.def("record_counter",
               nb::overload_cast<std::string_view, double>(&profiler::RecordCounter), "name"_a,
               "value"_a);
    module.def("mark", nb::overload_cast<profiler::ZoneId>(&profiler::Mark), "id"_a);
    module.def("mark", nb::overload_cast<std::string_view>(&profiler::Mark), "name"_a);

    nb::class_<PythonScopedZone>(module, "ScopedZone")
        .def(
            "__init__",
            [](PythonScopedZone* scoped, profiler::ZoneId zone) {
                new (scoped) PythonScopedZone{zone, std::nullopt};
            },
            "zone"_a)
        .def(
            "__init__",
            [](PythonScopedZone* scoped, std::string_view name) {
                new (scoped) PythonScopedZone{profiler::ZoneId::Named(name), std::nullopt};
            },
            "name"_a)
        .def_ro("zone", &PythonScopedZone::zone)
        .def(
            "__enter__",
            [](PythonScopedZone& scoped) -> PythonScopedZone& {
                if (scoped.open) {
                    throw nb::value_error("this ScopedZone is already open");
                }
                scoped.open.emplace(scoped.zone);
                return scoped;
            },
            nb::lock_self(), nb::rv_policy::reference)
        .def(
            "__exit__",
            [](PythonScopedZone& scoped, const nb::args&) {
                scoped.open.reset();
                return false;
            },
            nb::lock_self(), nb::sig("def __exit__(self, *args: object) -> bool"));
}

} // namespace chrono_compute::python
