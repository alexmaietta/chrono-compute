// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/util/version.h"

#include <fmt/format.h>
#include <nanobind/operators.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/string_view.h>

#include "bindings.h"

namespace chrono_compute::python {

using namespace nb::literals;

void BindUtilVersion(nb::module_& module) {
    nb::class_<util::Version>(module, "Version")
        .def(
            "__init__",
            [](util::Version* version, int major, int minor, int patch) {
                new (version) util::Version{major, minor, patch};
            },
            "major"_a = 0, "minor"_a = 0, "patch"_a = 0)
        .def_ro("major", &util::Version::major)
        .def_ro("minor", &util::Version::minor)
        .def_ro("patch", &util::Version::patch)
        // NOLINTBEGIN(misc-redundant-expression)
        .def(nb::self == nb::self, nb::sig("def __eq__(self, arg: object, /) -> bool"))
        .def(nb::self != nb::self, nb::sig("def __ne__(self, arg: object, /) -> bool"))
        .def(nb::self < nb::self)
        .def(nb::self <= nb::self)
        .def(nb::self > nb::self)
        .def(nb::self >= nb::self)
        // NOLINTEND(misc-redundant-expression)
        .def("__hash__",
             [](const util::Version& version) {
                 return nb::hash(nb::make_tuple(version.major, version.minor, version.patch));
             })
        .def("to_string", &util::Version::ToString)
        .def("__str__", &util::Version::ToString)
        .def("__repr__", [](const util::Version& version) {
            return fmt::format("Version({}, {}, {})", version.major, version.minor, version.patch);
        });

    nb::class_<util::BuildInfo>(module, "BuildInfo")
        .def_ro("version", &util::BuildInfo::version)
        .def_ro("commit", &util::BuildInfo::commit)
        .def_ro("modified", &util::BuildInfo::modified)
        .def_ro("commit_date", &util::BuildInfo::commitDate)
        .def_ro("build_date", &util::BuildInfo::buildDate)
        .def_ro("full_version", &util::BuildInfo::fullVersion);

    module.def("get_build_info", &util::GetBuildInfo, nb::rv_policy::reference);
}

} // namespace chrono_compute::python
