// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <nanobind/nanobind.h>

namespace chrono_compute::python {

namespace nb = nanobind;

void BindTensorDLPack(nb::module_& module);

void BindTensorDType(nb::module_& module);

void BindTensorClass(nb::module_& module);

void BindTensorOperations(nb::module_& module);

} // namespace chrono_compute::python
