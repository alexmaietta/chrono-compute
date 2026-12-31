// SPDX-License-Identifier: BSD-3-Clause

#include <cstdint>
#include <optional>
#include <string>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>

#include "bindings.h"
#include "chrono_compute/runtime/interop/Vulkan.h"

namespace nb = nanobind;
using namespace nb::literals;

namespace chrono_compute::python {

namespace {

struct QueueLockScope {
    Stream stream;
    std::optional<vulkan::QueueLock> lock;
};

template <typename Handle>
uintptr_t ToAddress(Handle handle)
{
    return reinterpret_cast<uintptr_t>(handle);
}

template <typename Handle>
Handle ToHandle(uintptr_t address)
{
    return reinterpret_cast<Handle>(address);
}

using InstanceCreator = nb::typed<nb::callable, uintptr_t(uintptr_t)>;
using PhysicalDeviceChooser = nb::typed<nb::callable, uintptr_t(uintptr_t)>;
using DeviceCreator = nb::typed<nb::callable, uintptr_t(uintptr_t, uintptr_t)>;

vulkan::DeviceHooks DescribeHooks(
    const InstanceCreator& create_instance,
    const PhysicalDeviceChooser& choose_physical_device,
    const DeviceCreator& create_device
)
{
    return {
        [create_instance](const VkInstanceCreateInfo& info) {
            return ToHandle<VkInstance>(nb::cast<uintptr_t>(create_instance(ToAddress(&info))));
        },
        [choose_physical_device](VkInstance instance) {
            return ToHandle<VkPhysicalDevice>(
                nb::cast<uintptr_t>(choose_physical_device(ToAddress(instance)))
            );
        },
        [create_device](VkPhysicalDevice physical_device, const VkDeviceCreateInfo& info) {
            return ToHandle<VkDevice>(
                nb::cast<uintptr_t>(create_device(ToAddress(physical_device), ToAddress(&info)))
            );
        },
    };
}

void BindHandles(nb::module_& module)
{
    nb::class_<vulkan::DeviceHooks>(module, "DeviceHooks")
        .def(
            "__init__",
            [](vulkan::DeviceHooks* hooks,
               const InstanceCreator& create_instance,
               const PhysicalDeviceChooser& choose_physical_device,
               const DeviceCreator& create_device) {
                new (hooks) vulkan::DeviceHooks(
                    DescribeHooks(create_instance, choose_physical_device, create_device)
                );
            },
            "create_instance"_a,
            "choose_physical_device"_a,
            "create_device"_a
        );

    nb::class_<vulkan::DeviceHandles>(module, "DeviceHandles")
        .def_prop_ro(
            "instance",
            [](const vulkan::DeviceHandles& handles) { return ToAddress(handles.instance); }
        )
        .def_prop_ro(
            "physical_device",
            [](const vulkan::DeviceHandles& handles) { return ToAddress(handles.physical_device); }
        )
        .def_prop_ro("device", [](const vulkan::DeviceHandles& handles) {
            return ToAddress(handles.device);
        });

    nb::class_<vulkan::QueueHandle>(module, "QueueHandle")
        .def_prop_ro(
            "queue", [](const vulkan::QueueHandle& handle) { return ToAddress(handle.queue); }
        )
        .def_ro("family", &vulkan::QueueHandle::family)
        .def_ro("index", &vulkan::QueueHandle::index);
}

void BindQueueLock(nb::module_& module)
{
    nb::class_<QueueLockScope>(module, "QueueLock")
        .def(
            "__init__",
            [](QueueLockScope* scope, const Stream& stream) {
                new (scope) QueueLockScope{stream, {}};
            },
            "stream"_a
        )
        .def_prop_ro("stream", [](const QueueLockScope& scope) { return scope.stream; })
        .def(
            "__enter__",
            [](QueueLockScope& scope) {
                const nb::gil_scoped_release unlocked;
                scope.lock.emplace(scope.stream);
            }
        )
        .def(
            "__exit__",
            [](QueueLockScope& scope, nb::handle, nb::handle, nb::handle) { scope.lock.reset(); },
            "exc_type"_a.none(),
            "exc_value"_a.none(),
            "traceback"_a.none()
        );
}

void BindFunctions(nb::module_& module)
{
    module.def("create_device", &vulkan::CreateDevice, "alias"_a, "hooks"_a);
    module.def(
        "get_device_handles",
        [](const DeviceArgument& device) { return vulkan::GetDeviceHandles(device); },
        "device"_a
    );
    module.def(
        "get_queue_handle",
        [](const Stream& stream) { return vulkan::GetQueueHandle(stream); },
        "stream"_a
    );
    module.def(
        "wrap_texture",
        [](const DeviceArgument& device, uintptr_t image, const TextureDesc& desc, int layout) {
            return vulkan::WrapTexture(
                device, ToHandle<VkImage>(image), desc, static_cast<VkImageLayout>(layout)
            );
        },
        "device"_a,
        "image"_a,
        "desc"_a,
        "layout"_a
    );
    module.def(
        "get_texture_handle",
        [](const Texture& texture) { return ToAddress(vulkan::GetTextureHandle(texture)); },
        "texture"_a
    );
}

}  // namespace

void BindVulkan(nb::module_& module)
{
    nb::module_ vulkan = module.def_submodule("_vulkan");
    BindHandles(vulkan);
    BindQueueLock(vulkan);
    BindFunctions(vulkan);
}

}  // namespace chrono_compute::python
