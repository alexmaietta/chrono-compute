// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/execution/launch.h"

#include <nanobind/stl/variant.h>

#include "bindings.h"

namespace chrono_compute::python {

using namespace nb::literals;

void BindDeviceLaunch(nb::module_& module) {
    nb::class_<device::Threads>(module, "Threads")
        .def(nb::init<uint64_t, uint64_t, uint64_t>(), "width"_a = 1, "height"_a = 1, "depth"_a = 1)
        .def_rw("x", &device::Threads::x)
        .def_rw("y", &device::Threads::y)
        .def_rw("z", &device::Threads::z);

    nb::class_<device::Groups>(module, "Groups")
        .def(
            "__init__",
            [](device::Groups* groups, uint32_t x, uint32_t y, uint32_t z) {
                new (groups) device::Groups{x, y, z};
            },
            "x"_a = 1, "y"_a = 1, "z"_a = 1)
        .def_rw("x", &device::Groups::x)
        .def_rw("y", &device::Groups::y)
        .def_rw("z", &device::Groups::z);

    module.def("count_groups", &device::CountGroups, "group_size"_a, "extent"_a);
}

} // namespace chrono_compute::python
