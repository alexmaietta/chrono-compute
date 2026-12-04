// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <nanobind/nanobind.h>

namespace chrono_compute::python {

namespace nb = nanobind;

void BindProfilerZone(nb::module_& module);

void BindProfilerFrame(nb::module_& module);

void BindProfilerTrack(nb::module_& module);

void BindProfilerRecord(nb::module_& module);

void BindProfilerSink(nb::module_& module);

void BindProfilerReport(nb::module_& module);

void BindProfilerTrace(nb::module_& module);

} // namespace chrono_compute::python
