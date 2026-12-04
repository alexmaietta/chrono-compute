// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <nanobind/nanobind.h>

namespace chrono_compute::python {

namespace nb = nanobind;

void BindUtilError(nb::module_& module);

void BindUtilVersion(nb::module_& module);

void BindUtilLog(nb::module_& module);

void BindUtilText(nb::module_& module);

void BindUtilEnvironment(nb::module_& module);

void BindUtilRetirement(nb::module_& module);

void BindUtilLibrary(nb::module_& module);

void BindUtilHandle(nb::module_& module);

void BindUtilMessage(nb::module_& module);

} // namespace chrono_compute::python
