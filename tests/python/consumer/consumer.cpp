// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/device.h"
#include "chrono_compute/nanobind/casters.h"
#include "chrono_compute_consumer/arithmetic.h"

namespace nb = nanobind;

using chrono_compute::device::Buffer;
using chrono_compute::device::Device;
using chrono_compute::device::EntryPointInfo;
using chrono_compute::device::Ref;

NB_MODULE(chrono_compute_consumer, module) {
    nb::module_::import_("chrono_compute.device");

    module.def("buffer_device",
               [](Ref<Buffer> buffer) { return Ref<Device>(&buffer->GetDevice()); });
    module.def(
        "buffer_view", [](Ref<Buffer> buffer) { return buffer->HostView(); },
        nb::keep_alive<0, 1>());

    module.attr("add_scalar") = nb::cast(
        static_cast<const EntryPointInfo&>(test::kernels::AddScalar), nb::rv_policy::reference);
    module.attr("copy_values") = nb::cast(
        static_cast<const EntryPointInfo&>(test::kernels::CopyValues), nb::rv_policy::reference);
}
