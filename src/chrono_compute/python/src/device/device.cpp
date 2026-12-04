// SPDX-License-Identifier: BSD-3-Clause
#include "../bindings.h"
#include "bindings.h"

namespace chrono_compute::python {

void BindDevice(nb::module_& module) {
    BindDeviceEntryPoint(module);
}

} // namespace chrono_compute::python
