// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/util/error.h"

#include "bindings.h"

namespace chrono_compute::python {

void BindUtilError(nb::module_& module) {
    nb::exception<util::Error> error(module, "Error", PyExc_RuntimeError);
    nb::exception<util::UnsupportedError>(module, "UnsupportedError", error);
    nb::exception<util::DeviceLostError>(module, "DeviceLostError", error);
    nb::exception<util::OutOfMemoryError>(module, "OutOfMemoryError", error);
}

} // namespace chrono_compute::python
