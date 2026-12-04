// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <string>

#include <nanobind/nanobind.h>

#include "chrono_compute/device/device.h"
#include "chrono_compute/device/execution/queue.h"

namespace chrono_compute::python {

namespace nb = nanobind;

void BindDeviceEntryPoint(nb::module_& module);

void BindDeviceAdapter(nb::module_& module);

void BindDeviceBuffer(nb::module_& module);

void BindDeviceLaunch(nb::module_& module);

void BindDeviceOperation(nb::module_& module);

void BindDeviceQueue(nb::module_& module);

void BindDeviceRuntime(nb::module_& module);

nb::object CastQueue(device::CommandQueue& queue);

device::Ref<device::Buffer> BorrowPythonMemory(device::Device& device, const nb::object& memory,
                                               std::string label);

} // namespace chrono_compute::python
