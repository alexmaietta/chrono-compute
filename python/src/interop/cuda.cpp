// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/interop/Cuda.h"

#include <utility>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>

#include "bindings.h"

namespace nb = nanobind;
using namespace nb::literals;

namespace chrono_compute::python {

void BindCuda(nb::module_& module)
{
    nb::module_ submodule = module.def_submodule("_cuda");
    submodule.def(
        "find_ordinal",
        [](const DeviceArgument& device) { return cuda::FindOrdinal(device); },
        "device"_a
    );
    submodule.def(
        "find_driver",
        [](const DeviceArgument& device) { return cuda::FindDriver(device); },
        "device"_a
    );
    submodule.def("find_device", &cuda::FindDevice, "ordinal"_a, "kind"_a = BackendKind::Cuda);
    submodule.def("get_stream_handle", &cuda::GetStreamHandle, "stream"_a);
    submodule.def(
        "wrap_stream",
        [](const DeviceArgument& device, uint64_t handle) {
            return cuda::WrapStream(device, handle);
        },
        "device"_a,
        "handle"_a
    );
    submodule.def(
        "wait_for_device",
        [](uint64_t stream_handle, const DeviceArgument& device) {
            cuda::WaitForDevice(stream_handle, device);
        },
        "stream_handle"_a,
        "device"_a,
        nb::call_guard<nb::gil_scoped_release>()
    );
    submodule.def(
        "wait_for_stream",
        &cuda::WaitForStream,
        "stream"_a,
        "stream_handle"_a,
        nb::call_guard<nb::gil_scoped_release>()
    );
    submodule.def(
        "wrap_buffer",
        [](const DeviceArgument& device, uint64_t ptr, size_t size, nb::object owner) {
            return cuda::WrapBuffer(device, ptr, size, RetainPythonValue(std::move(owner)));
        },
        "device"_a,
        "ptr"_a,
        "size"_a,
        "owner"_a.none() = nb::none()
    );

    nb::class_<cuda::MappedBuffer>(submodule, "MappedBuffer")
        .def(nb::init<const Buffer&>(), "buffer"_a)
        .def_prop_ro("buffer", [](const cuda::MappedBuffer& mapped) { return mapped.GetBuffer(); })
        .def_prop_ro("ordinal", &cuda::MappedBuffer::GetOrdinal)
        .def_prop_ro("ptr", &cuda::MappedBuffer::GetPtr)
        .def(
            "copy_from",
            &cuda::MappedBuffer::CopyFrom,
            "source"_a,
            "size"_a,
            "stream_handle"_a,
            nb::call_guard<nb::gil_scoped_release>()
        );
}

}  // namespace chrono_compute::python
