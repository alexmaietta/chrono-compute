// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/util/retirement.h"

#include <nanobind/stl/function.h>

#include "bindings.h"

namespace chrono_compute::python {

using namespace nb::literals;

void BindUtilRetirement(nb::module_& module) {
    using Unlocked = nb::call_guard<nb::gil_scoped_release>;

    nb::class_<util::Retirement>(module, "Retirement")
        .def(nb::init<>())
        .def("retire", &util::Retirement::Retire, "release"_a, Unlocked())
        .def("pin", &util::Retirement::Pin, Unlocked())
        .def("unpin", &util::Retirement::Unpin, "generation"_a, "finished"_a.none() = nb::none(),
             Unlocked())
        .def("set_generation", &util::Retirement::SetGeneration, "generation"_a, Unlocked())
        .def("drain", &util::Retirement::Drain, Unlocked())
        .def("is_visible", &util::Retirement::IsVisible, "since"_a, Unlocked())
        .def_prop_ro("generation", &util::Retirement::Generation, Unlocked())
        .def_prop_ro("deferred_count", &util::Retirement::DeferredCount, Unlocked());
}

} // namespace chrono_compute::python
