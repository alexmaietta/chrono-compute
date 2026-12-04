// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstddef>
#include <memory>
#include <string>

#include <nanobind/nanobind.h>

#include "chrono_compute/device/device.h"
#include "chrono_compute/device/execution/queue.h"
#include "chrono_compute/util/span.h"

namespace chrono_compute::python {

namespace nb = nanobind;

void BindDeviceEntryPoint(nb::module_& module);

void BindDeviceAdapter(nb::module_& module);

void BindDeviceBuffer(nb::module_& module);

void BindDeviceLaunch(nb::module_& module);

void BindDeviceOperation(nb::module_& module);

void BindDeviceQueue(nb::module_& module);

void BindDeviceRuntime(nb::module_& module);

struct PythonMemory {
    util::Span<std::byte> bytes;
    std::shared_ptr<void> keep;
};

nb::object CastQueue(device::CommandQueue& queue);

struct KeepQueueAlive {
    static void precall(PyObject**, size_t, nb::detail::cleanup_list*) {}

    static void postcall(PyObject**, size_t, nb::handle result) {
        const auto& operation = nb::cast<const device::Operation&>(result);
        if (operation.queue) {
            nb::keep_alive_obj(result, CastQueue(*operation.queue));
        }
    }
};

PythonMemory HoldPythonMemory(const nb::object& memory);

device::Ref<device::Buffer> BorrowPythonMemory(device::Device& device, const nb::object& memory,
                                               std::string label);

} // namespace chrono_compute::python
