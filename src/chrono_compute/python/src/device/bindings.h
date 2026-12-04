// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <nanobind/nanobind.h>

namespace chrono_compute::python {

namespace nb = nanobind;

void BindDeviceEntryPoint(nb::module_& module);

} // namespace chrono_compute::python
