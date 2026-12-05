// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/profiler/zone.h"

#include <fmt/format.h>
#include <nanobind/operators.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>
#include <nanobind/stl/vector.h>

#include "bindings.h"

namespace chrono_compute::python {
namespace {

using namespace nb::literals;

template <class Id> nb::class_<Id> BindNamedId(nb::module_& module, const char* type) {
    return nb::class_<Id>(module, type)
        .def_static("named", &Id::Named, "name"_a)
        .def_static("from_index", &Id::FromIndex, "index"_a)
        .def_prop_ro("name", &Id::Name)
        .def_prop_ro("index", &Id::Index)
        // NOLINTBEGIN(misc-redundant-expression)
        .def(nb::self == nb::self, nb::sig("def __eq__(self, arg: object, /) -> bool"))
        .def(nb::self != nb::self, nb::sig("def __ne__(self, arg: object, /) -> bool"))
        // NOLINTEND(misc-redundant-expression)
        .def("__hash__", &Id::Index)
        .def("__repr__", [type](const Id& id) { return fmt::format("{}('{}')", type, id.Name()); });
}

} // namespace

void BindProfilerZone(nb::module_& module) {
    BindNamedId<profiler::ZoneId>(module, "ZoneId");
    BindNamedId<profiler::Domain>(module, "Domain")
        .def_static("main", &profiler::Domain::Main)
        .def_static("current", &profiler::Domain::Current);

    module.def("get_domains", &profiler::GetDomains);
    module.def("set_thread_domain", &profiler::SetThreadDomain, "domain"_a);
}

} // namespace chrono_compute::python
