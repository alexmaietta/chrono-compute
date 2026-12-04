// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/execution/operation.h"

#include "bindings.h"
#include "chrono_compute/device/execution/queue.h"
#include "chrono_compute/nanobind/casters.h"

namespace chrono_compute::python {

void BindDeviceOperation(nb::module_& module) {
    nb::enum_<device::QueueKind>(module, "QueueKind")
        .value("COMPUTE", device::QueueKind::Compute)
        .value("COPY", device::QueueKind::Copy);

    nb::class_<device::Operation>(module, "Operation")
        .def(nb::init<>())
        .def_prop_ro(
            "queue",
            [](const device::Operation& operation) {
                return operation.queue ? CastQueue(*operation.queue) : nb::none();
            },
            nb::sig("def queue(self, /) -> CommandQueue | None"))
        .def_ro("value", &device::Operation::value)
        .def("ready", &device::Operation::Ready)
        .def("wait", &device::Operation::Wait, nb::call_guard<nb::gil_scoped_release>());

    nb::class_<device::Download, device::Operation>(module, "Download")
        .def(
            "bytes", [](const device::Download& download) { return download.Bytes(); },
            nb::keep_alive<0, 1>(), nb::call_guard<nb::gil_scoped_release>());
}

} // namespace chrono_compute::python
