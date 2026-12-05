// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/interop.h"

#include "bindings.h"
#include "chrono_compute/device/device.h"
#include "chrono_compute/device/execution/timeline.h"
#include "chrono_compute/nanobind/casters.h"

namespace chrono_compute::python {

using namespace nb::literals;

namespace {

nb::bytes CopyUuid(const std::array<uint8_t, device::kUuidBytes>& uuid) {
    return nb::bytes(uuid.data(), uuid.size());
}

} // namespace

void BindDeviceInterop(nb::module_& module) {
    nb::enum_<device::HandleType>(module, "HandleType")
        .value("OPAQUE_FD", device::HandleType::OpaqueFd)
        .value("OPAQUE_WIN32", device::HandleType::OpaqueWin32)
        .value("DMA_BUF", device::HandleType::DmaBuf)
        .value("METAL_SHARED", device::HandleType::MetalShared);

    nb::enum_<device::TextureLayout>(module, "TextureLayout")
        .value("UNDEFINED", device::TextureLayout::Undefined)
        .value("GENERAL", device::TextureLayout::General)
        .value("COLOR_ATTACHMENT", device::TextureLayout::ColorAttachment)
        .value("DEPTH_STENCIL_ATTACHMENT", device::TextureLayout::DepthStencilAttachment)
        .value("SHADER_READ_ONLY", device::TextureLayout::ShaderReadOnly)
        .value("TRANSFER_SOURCE", device::TextureLayout::TransferSource)
        .value("TRANSFER_DESTINATION", device::TextureLayout::TransferDestination)
        .value("PRESENT", device::TextureLayout::Present);

    nb::class_<device::ExportedMemory>(module, "ExportedMemory")
        .def(nb::init<>())
        .def_rw("handle_type", &device::ExportedMemory::handleType)
        .def_rw("handle", &device::ExportedMemory::handle)
        .def_rw("size", &device::ExportedMemory::size)
        .def_rw("offset", &device::ExportedMemory::offset)
        .def_rw("dedicated", &device::ExportedMemory::dedicated)
        .def_prop_ro(
            "device_uuid",
            [](const device::ExportedMemory& memory) { return CopyUuid(memory.deviceUuid); })
        .def_rw("layout", &device::ExportedMemory::layout);

    nb::class_<device::ExportedTimeline>(module, "ExportedTimeline")
        .def(nb::init<>())
        .def_rw("handle_type", &device::ExportedTimeline::handleType)
        .def_rw("handle", &device::ExportedTimeline::handle)
        .def_prop_ro("device_uuid", [](const device::ExportedTimeline& timeline) {
            return CopyUuid(timeline.deviceUuid);
        });

    module.attr("IGNORED_QUEUE_FAMILY") = device::kIgnoredQueueFamily;

    nb::class_<device::TextureHandoff>(module, "TextureHandoff")
        .def(nb::init<>())
        .def_rw("layout", &device::TextureHandoff::layout)
        .def_rw("queue_family", &device::TextureHandoff::queueFamily);

    nb::class_<device::TimelineDesc>(module, "TimelineDesc")
        .def(nb::init<>())
        .def_rw("exportable", &device::TimelineDesc::exportable);

    nb::class_<device::Timeline>(module, "Timeline")
        .def("get_device",
             [](const device::Timeline& timeline) {
                 return device::Ref<device::Device>(&timeline.GetDevice());
             })
        .def("completed", &device::Timeline::Completed)
        .def("wait", &device::Timeline::Wait, "value"_a, nb::call_guard<nb::gil_scoped_release>())
        .def("export", &device::Timeline::Export);
}

} // namespace chrono_compute::python
