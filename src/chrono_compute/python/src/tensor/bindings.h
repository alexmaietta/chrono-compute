// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <nanobind/nanobind.h>

namespace chrono_compute::python {

namespace nb = nanobind;

void BindTensorDType(nb::module_& module);

void BindTensorClass(nb::module_& module);

void BindTensorCreation(nb::module_& module);

void BindTensorCopy(nb::module_& module);

} // namespace chrono_compute::python
