// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/tensor/dlpack.h"

#include <optional>

#include <fmt/format.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string_view.h>

#include "bindings.h"
#include "chrono_compute/device/device.h"
#include "chrono_compute/device/runtime.h"
#include "chrono_compute/nanobind/dlpack.h"
#include "chrono_compute/util/error.h"

namespace chrono_compute::python {

using namespace nb::literals;

namespace {

using device::CommandQueue;
using tensor::ExportDesc;
using tensor::ImportDesc;
using tensor::Tensor;

constexpr const char* kVersionedName = "dltensor_versioned";
constexpr const char* kUsedVersionedName = "used_dltensor_versioned";
constexpr const char* kUnversionedName = "dltensor";
constexpr const char* kUsedUnversionedName = "used_dltensor";

void ReleaseUnusedCapsule(PyObject* capsule) {
    if (!PyCapsule_IsValid(capsule, kVersionedName)) {
        return;
    }
    auto* managed =
        static_cast<DLManagedTensorVersioned*>(PyCapsule_GetPointer(capsule, kVersionedName));
    if (managed->deleter != nullptr) {
        managed->deleter(managed);
    }
}

nb::capsule ExportCapsule(CommandQueue& queue, const Tensor& exported, const ExportDesc& desc) {
    DLManagedTensorVersioned* managed = nullptr;
    {
        const nb::gil_scoped_release release;
        managed = tensor::ToDLPack(queue, exported, desc);
    }
    PyObject* capsule = PyCapsule_New(managed, kVersionedName, ReleaseUnusedCapsule);
    if (capsule == nullptr) {
        managed->deleter(managed);
        throw nb::python_error();
    }
    return nb::steal<nb::capsule>(capsule);
}

nb::capsule ExportOnItsQueue(const Tensor& exported, const ExportDesc& desc) {
    return ExportCapsule(device::SelectQueue(exported.Storage()), exported, desc);
}

template <class Managed>
Managed* ConsumeCapsule(const nb::capsule& capsule, const char* name, const char* usedName) {
    auto* managed = static_cast<Managed*>(PyCapsule_GetPointer(capsule.ptr(), name));
    if (managed == nullptr || PyCapsule_SetName(capsule.ptr(), usedName) != 0) {
        throw nb::python_error();
    }
    return managed;
}

Tensor ImportCapsule(device::Device& device, const nb::capsule& capsule, const ImportDesc& desc) {
    if (PyCapsule_IsValid(capsule.ptr(), kVersionedName)) {
        return tensor::FromDLPack(
            device,
            ConsumeCapsule<DLManagedTensorVersioned>(capsule, kVersionedName, kUsedVersionedName),
            desc);
    }
    if (PyCapsule_IsValid(capsule.ptr(), kUnversionedName)) {
        return tensor::FromDLPack(
            device,
            ConsumeCapsule<DLManagedTensor>(capsule, kUnversionedName, kUsedUnversionedName), desc);
    }
    throw util::Error(
        fmt::format("from_dlpack takes an unused \"{}\" or \"{}\" capsule, not \"{}\"",
                    kVersionedName, kUnversionedName, PyCapsule_GetName(capsule.ptr())));
}

Tensor ImportOnCurrentDevice(const nb::capsule& capsule, const ImportDesc& desc) {
    return ImportCapsule(device::CurrentDevice(), capsule, desc);
}

} // namespace

void BindTensorDLPack(nb::module_& module) {
    module.attr("UNORDERED_STREAM") = tensor::kUnorderedStream;

    nb::enum_<tensor::Access>(module, "Access")
        .value("READ", tensor::Access::Read)
        .value("WRITE", tensor::Access::Write);

    nb::enum_<tensor::CopyPolicy>(module, "CopyPolicy")
        .value("NEVER", tensor::CopyPolicy::Never)
        .value("IF_NEEDED", tensor::CopyPolicy::IfNeeded)
        .value("ALWAYS", tensor::CopyPolicy::Always);

    nb::class_<ExportDesc>(module, "ExportDesc")
        .def(
            "__init__",
            [](ExportDesc* desc, std::optional<int64_t> stream, std::optional<DLDevice> device) {
                new (desc) ExportDesc{stream, device};
            },
            "stream"_a = nb::none(), "device"_a = nb::none())
        .def_rw("stream", &ExportDesc::stream)
        .def_rw("device", &ExportDesc::device);

    nb::class_<ImportDesc>(module, "ImportDesc")
        .def(
            "__init__",
            [](ImportDesc* desc, tensor::Access access, tensor::CopyPolicy copy) {
                new (desc) ImportDesc{access, copy};
            },
            "access"_a = tensor::Access::Write, "copy"_a = tensor::CopyPolicy::Never)
        .def_rw("access", &ImportDesc::access)
        .def_rw("copy", &ImportDesc::copy);

    module.def("dl_device_type_name", &tensor::DLDeviceTypeName, "type"_a);
    module.def("dlpack_device", &tensor::DLPackDevice, "tensor"_a);
    module.def("to_dlpack", &ExportCapsule, "queue"_a, "tensor"_a, "desc"_a = ExportDesc{},
               nb::sig("def to_dlpack(queue: chrono_compute.device.CommandQueue, tensor: Tensor, "
                       "desc: ExportDesc = ...) -> typing_extensions.CapsuleType"));
    module.def("to_dlpack", &ExportOnItsQueue, "tensor"_a, "desc"_a = ExportDesc{},
               nb::sig("def to_dlpack(tensor: Tensor, desc: ExportDesc = ...) -> "
                       "typing_extensions.CapsuleType"));
    module.def("from_dlpack", &ImportCapsule, "device"_a, "capsule"_a, "desc"_a = ImportDesc{},
               nb::sig("def from_dlpack(device: chrono_compute.device.Device, capsule: "
                       "typing_extensions.CapsuleType, desc: ImportDesc = ...) -> Tensor"));
    module.def("from_dlpack", &ImportOnCurrentDevice, "capsule"_a, "desc"_a = ImportDesc{},
               nb::sig("def from_dlpack(capsule: typing_extensions.CapsuleType, desc: ImportDesc "
                       "= ...) -> Tensor"));
}

} // namespace chrono_compute::python
