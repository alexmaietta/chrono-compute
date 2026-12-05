// SPDX-License-Identifier: BSD-3-Clause
#include <array>
#include <cstddef>

#include "chrono_compute/device/device.h"
#include "chrono_compute/nanobind/casters.h"
#include "chrono_compute/nanobind/dlpack.h"
#include "chrono_compute/tensor/dlpack.h"
#include "chrono_compute/tensor/tensor.h"
#include "chrono_compute_consumer/arithmetic.h"

namespace nb = nanobind;

using chrono_compute::device::Buffer;
using chrono_compute::device::Device;
using chrono_compute::device::EntryPointInfo;
using chrono_compute::device::Ref;
using chrono_compute::tensor::Tensor;

constexpr std::array<size_t, 2> kSwappedAxes{1, 0};

NB_MODULE(chrono_compute_consumer, module) {
    nb::module_::import_("chrono_compute.device");
    nb::module_::import_("chrono_compute.tensor");

    module.def("buffer_device",
               [](Ref<Buffer> buffer) { return Ref<Device>(&buffer->GetDevice()); });
    module.def(
        "buffer_view", [](Ref<Buffer> buffer) { return buffer->HostView(); },
        nb::keep_alive<0, 1>());
    module.def("transpose", [](const Tensor& tensor) { return tensor.Permute(kSwappedAxes); });
    module.def("dlpack_device", &chrono_compute::tensor::DLPackDevice);

    module.attr("add_scalar") = nb::cast(
        static_cast<const EntryPointInfo&>(test::kernels::AddScalar), nb::rv_policy::reference);
    module.attr("add_table") = nb::cast(static_cast<const EntryPointInfo&>(test::kernels::AddTable),
                                        nb::rv_policy::reference);
    module.attr("copy_values") = nb::cast(
        static_cast<const EntryPointInfo&>(test::kernels::CopyValues), nb::rv_policy::reference);
}
