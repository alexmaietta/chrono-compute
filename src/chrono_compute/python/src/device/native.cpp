// SPDX-License-Identifier: BSD-3-Clause
#include <memory>

#include <nanobind/stl/function.h>
#include <nanobind/stl/shared_ptr.h>

#include "bindings.h"
#include "chrono_compute/device/native/cuda.h"
#include "chrono_compute/device/native/hip.h"
#include "chrono_compute/device/native/metal.h"
#include "chrono_compute/device/native/vulkan.h"
#include "chrono_compute/nanobind/casters.h"

namespace chrono_compute::python {

using namespace nb::literals;

namespace {

void BindVulkan(nb::module_& module) {
    using namespace device::vulkan;

    nb::class_<Adoption, device::Adoption>(module, "Adoption")
        .def(nb::init<>())
        .def_rw("create_instance", &Adoption::createInstance)
        .def_rw("pick_adapter", &Adoption::pickAdapter)
        .def_rw("create_device", &Adoption::createDevice)
        .def_rw("get_instance_proc_addr", &Adoption::getInstanceProcAddr);

    nb::class_<DeviceHandles>(module, "DeviceHandles")
        .def(nb::init<>())
        .def_rw("instance", &DeviceHandles::instance)
        .def_rw("physical_device", &DeviceHandles::physicalDevice)
        .def_rw("device", &DeviceHandles::device)
        .def_rw("queue_family", &DeviceHandles::queueFamily)
        .def_rw("queue_index", &DeviceHandles::queueIndex);

    nb::class_<BufferHandle>(module, "BufferHandle")
        .def(nb::init<>())
        .def_rw("buffer", &BufferHandle::buffer)
        .def_rw("offset", &BufferHandle::offset);

    nb::class_<ImageHandle>(module, "ImageHandle")
        .def(nb::init<>())
        .def_rw("image", &ImageHandle::image)
        .def_rw("format", &ImageHandle::format)
        .def_rw("layout", &ImageHandle::layout);

    nb::class_<Bindings>(module, "Bindings")
        .def(nb::init<>())
        .def_rw("pipeline_layout", &Bindings::pipelineLayout)
        .def_rw("bindless_set", &Bindings::bindlessSet)
        .def_rw("push_constant_bytes", &Bindings::pushConstantBytes);

    module.def("get_handles", &GetHandles, "device"_a);
    module.def("get_buffer_handle", &GetBufferHandle, "range"_a);
    module.def("get_image_handle", &GetImageHandle, "texture"_a);
    module.def("describe_bindings", &DescribeBindings, "device"_a);
    module.def("run_exclusive", &RunExclusive, "queue"_a, "work"_a);
    module.def("import_image", &ImportImage, "device"_a, "image"_a, "desc"_a, "handoff"_a);
    module.def("release_image", &ReleaseImage, "queue"_a, "texture"_a, "handoff"_a);
    module.def("present", &Present, "queue"_a, "present_info"_a);
}

template <class AdoptionType> void BindContextAdoption(nb::module_& module) {
    nb::class_<AdoptionType, device::Adoption>(module, "Adoption")
        .def(nb::init<>())
        .def_rw("context", &AdoptionType::context);
}

void BindCuda(nb::module_& module) {
    BindContextAdoption<device::cuda::Adoption>(module);
    module.def("get_context", &device::cuda::GetContext, "device"_a);
}

void BindHip(nb::module_& module) {
    BindContextAdoption<device::hip::Adoption>(module);
    module.def("get_context", &device::hip::GetContext, "device"_a);
}

void BindMetal(nb::module_& module) {
    using namespace device::metal;

    nb::class_<Adoption, device::Adoption>(module, "Adoption")
        .def(nb::init<>())
        .def_rw("device", &Adoption::device)
        .def_rw("queue", &Adoption::queue);

    nb::class_<DeviceHandles>(module, "DeviceHandles")
        .def(nb::init<>())
        .def_rw("device", &DeviceHandles::device)
        .def_rw("queue", &DeviceHandles::queue);

    module.def("get_handles", &GetHandles, "device"_a);
}

} // namespace

void BindDeviceNative(nb::module_& module) {
    nb::module_ vulkan = module.def_submodule("vulkan");
    BindVulkan(vulkan);
    nb::module_ cuda = module.def_submodule("cuda");
    BindCuda(cuda);
    nb::module_ hip = module.def_submodule("hip");
    BindHip(hip);
    nb::module_ metal = module.def_submodule("metal");
    BindMetal(metal);
}

} // namespace chrono_compute::python
