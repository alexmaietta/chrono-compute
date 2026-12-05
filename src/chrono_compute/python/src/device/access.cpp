// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/execution/access.h"

#include <nanobind/stl/variant.h>

#include "bindings.h"
#include "chrono_compute/device/device.h"
#include "chrono_compute/nanobind/casters.h"

namespace chrono_compute::python {

using namespace nb::literals;

void BindDeviceAccess(nb::module_& module) {
    nb::enum_<device::AccessMode>(module, "AccessMode")
        .value("READ", device::AccessMode::Read)
        .value("WRITE", device::AccessMode::Write);

    nb::enum_<device::Stages>(module, "Stages", nb::is_flag())
        .value("NONE", device::Stages::None)
        .value("TRANSFER", device::Stages::Transfer)
        .value("COMPUTE", device::Stages::Compute)
        .value("ACCEL_BUILD", device::Stages::AccelBuild)
        .value("RAY_TRACING", device::Stages::RayTracing)
        .value("VERTEX", device::Stages::Vertex)
        .value("FRAGMENT", device::Stages::Fragment)
        .value("HOST", device::Stages::Host);

    nb::class_<device::TextureRange>(module, "TextureRange")
        .def(nb::init<device::Ref<device::Texture>, device::TextureView>(), "texture"_a,
             "view"_a = device::TextureView{})
        .def_rw("texture", &device::TextureRange::texture)
        .def_rw("view", &device::TextureRange::view);

    nb::class_<device::Access>(module, "Access")
        .def(
            "__init__",
            [](device::Access* access,
               std::variant<device::BufferRange, device::TextureRange> range,
               device::AccessMode mode) { new (access) device::Access{std::move(range), mode}; },
            "range"_a, "mode"_a = device::AccessMode::Read)
        .def_rw("range", &device::Access::range)
        .def_rw("mode", &device::Access::mode);
}

} // namespace chrono_compute::python
