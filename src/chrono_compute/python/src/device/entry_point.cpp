// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/programs/entry_point.h"

#include "bindings.h"

namespace chrono_compute::python {

void BindDeviceEntryPoint(nb::module_& module) {
    nb::enum_<device::KernelTarget>(module, "KernelTarget")
        .value("SPIRV", device::KernelTarget::Spirv)
        .value("CUDA", device::KernelTarget::Cuda)
        .value("METAL", device::KernelTarget::Metal)
        .value("WGSL", device::KernelTarget::Wgsl);

    nb::enum_<device::Determinism>(module, "Determinism")
        .value("NONE", device::Determinism::None)
        .value("RUN_TO_RUN", device::Determinism::RunToRun)
        .value("CROSS_BACKEND", device::Determinism::CrossBackend);
}

} // namespace chrono_compute::python
