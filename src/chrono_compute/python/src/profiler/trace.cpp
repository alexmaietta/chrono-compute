// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/profiler/trace.h"

#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "bindings.h"

namespace chrono_compute::python {

using namespace nb::literals;

void BindProfilerTrace(nb::module_& module) {
    module.def("format_trace", &profiler::FormatTrace, "frames"_a);
}

} // namespace chrono_compute::python
