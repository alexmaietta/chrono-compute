// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <nanobind/nanobind.h>

#include "chrono_compute/device/device.h"
#include "chrono_compute/tensor/tensor.h"

namespace chrono_compute::python {

namespace nb = nanobind;

void BindTensorBuffers(nb::module_& module);

void BindTensorDLPack(nb::module_& module);

void BindTensorDType(nb::module_& module);

void BindTensorClass(nb::module_& module);

void BindTensorOperations(nb::module_& module);

void BindTensorDLPackMethods(nb::class_<tensor::Tensor>& tensorClass);

void BindTensorProtocols(nb::module_& module, nb::class_<tensor::Tensor>& tensorClass);

device::Operation FillPythonNumber(const tensor::Tensor& destination, const nb::handle& number);

tensor::Tensor UploadPythonBuffer(device::Device& device, const nb::handle& source);

} // namespace chrono_compute::python
