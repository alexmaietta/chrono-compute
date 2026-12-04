// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <nanobind/nanobind.h>

namespace chrono_compute::python {

namespace nb = nanobind;

void BindUtil(nb::module_& module);

void BindProfiler(nb::module_& module);

void BindDevice(nb::module_& module);

void BindTensor(nb::module_& module);

} // namespace chrono_compute::python
