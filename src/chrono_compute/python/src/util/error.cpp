// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/util/error.h"

#include <nanobind/stl/string_view.h>

#include "bindings.h"

namespace chrono_compute::python {

void BindUtilError(nb::module_& module) {
    nb::exception<util::Error> error(module, "Error", PyExc_RuntimeError);
    // NOLINTBEGIN(bugprone-throw-keyword-missing,bugprone-unused-raii)
    nb::exception<util::UnsupportedError>(module, "UnsupportedError", error);
    nb::exception<util::DeviceLostError>(module, "DeviceLostError", error);
    nb::exception<util::OutOfMemoryError>(module, "OutOfMemoryError", error);
    // NOLINTEND(bugprone-throw-keyword-missing,bugprone-unused-raii)
    module.def("throw_unimplemented", &util::ThrowUnimplemented, nb::arg("what"));
}

} // namespace chrono_compute::python
