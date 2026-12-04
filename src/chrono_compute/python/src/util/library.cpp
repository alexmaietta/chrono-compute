// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/util/library.h"

#include <cstdint>
#include <optional>

#include <nanobind/stl/filesystem.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "bindings.h"

namespace chrono_compute::python {

using namespace nb::literals;

void BindUtilLibrary(nb::module_& module) {
    nb::class_<util::Library>(module, "Library")
        .def(nb::init<>())
        .def_static("load", &util::Library::Load, "names"_a,
                    "fallback_directories"_a = std::vector<std::string>())
        .def_static("find_loaded", &util::Library::FindLoaded, "names"_a)
        .def_static("open", &util::Library::Open, "file"_a)
        .def("__bool__", [](const util::Library& library) { return bool(library); })
        .def_prop_ro("name", &util::Library::Name)
        .def(
            "find_symbol",
            [](const util::Library& library, const char* name) -> std::optional<uintptr_t> {
                if (void* symbol = library.FindSymbol(name)) {
                    return reinterpret_cast<uintptr_t>(symbol);
                }
                return std::nullopt;
            },
            "name"_a);
}

} // namespace chrono_compute::python
