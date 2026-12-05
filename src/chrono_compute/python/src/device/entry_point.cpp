// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/programs/entry_point.h"

#include <vector>

#include <nanobind/stl/string_view.h>
#include <nanobind/stl/vector.h>

#include "bindings.h"

namespace chrono_compute::python {

using namespace nb::literals;

void BindDeviceEntryPoint(nb::module_& module) {
    nb::enum_<device::KernelTarget>(module, "KernelTarget")
        .value("SPIRV", device::KernelTarget::Spirv)
        .value("CUDA", device::KernelTarget::Cuda)
        .value("HIP", device::KernelTarget::Hip)
        .value("METAL", device::KernelTarget::Metal)
        .value("CPU", device::KernelTarget::Cpu);

    nb::enum_<device::Determinism>(module, "Determinism")
        .value("NONE", device::Determinism::None)
        .value("RUN_TO_RUN", device::Determinism::RunToRun)
        .value("CROSS_BACKEND", device::Determinism::CrossBackend);

    nb::enum_<device::ParamsPassing>(module, "ParamsPassing")
        .value("BY_VALUE", device::ParamsPassing::ByValue)
        .value("BY_ADDRESS", device::ParamsPassing::ByAddress);

    nb::class_<device::Size3>(module, "Size3")
        .def(
            "__init__",
            [](device::Size3* size, uint32_t x, uint32_t y, uint32_t z) {
                new (size) device::Size3{x, y, z};
            },
            "x"_a = 1, "y"_a = 1, "z"_a = 1)
        .def_rw("x", &device::Size3::x)
        .def_rw("y", &device::Size3::y)
        .def_rw("z", &device::Size3::z);

    nb::class_<device::KernelModule>(module, "KernelModule")
        .def_prop_ro("name", [](const device::KernelModule& kernels) { return kernels.name; })
        .def_prop_ro("hash", [](const device::KernelModule& kernels) { return kernels.hash; });

    nb::class_<device::EntryPointInfo>(module, "EntryPointInfo")
        .def_prop_ro("module", &device::EntryPointInfo::Module, nb::rv_policy::reference)
        .def_prop_ro("name", &device::EntryPointInfo::Name)
        .def_prop_ro("param_bytes", &device::EntryPointInfo::ParamBytes)
        .def_prop_ro("passing", &device::EntryPointInfo::Passing)
        .def_prop_ro("passed_bytes", &device::EntryPointInfo::PassedBytes)
        .def_prop_ro("group_size", &device::EntryPointInfo::GroupSize)
        .def_prop_ro("pointer_offsets", [](const device::EntryPointInfo& entry) {
            const util::Span<const uint32_t> offsets = entry.PointerOffsets();
            return std::vector<uint32_t>(offsets.begin(), offsets.end());
        });
}

} // namespace chrono_compute::python
