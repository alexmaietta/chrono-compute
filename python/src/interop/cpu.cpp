// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/interop/Cpu.h"

#include <utility>

#include <nanobind/nanobind.h>

#include "bindings.h"

namespace nb = nanobind;
using namespace nb::literals;

namespace chrono_compute::python {

void BindCpu(nb::module_& module)
{
    nb::module_ submodule = module.def_submodule("_cpu");
    submodule.def(
        "wrap_buffer",
        [](const DeviceArgument& device, uintptr_t ptr, size_t size, nb::object owner) {
            return cpu::WrapBuffer(
                device, reinterpret_cast<void*>(ptr), size, RetainPythonValue(std::move(owner))
            );
        },
        "device"_a,
        "ptr"_a,
        "size"_a,
        "owner"_a.none() = nb::none()
    );
}

}  // namespace chrono_compute::python
