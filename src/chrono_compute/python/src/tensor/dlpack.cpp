// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/tensor/dlpack.h"

#include <optional>
#include <utility>

#include <fmt/format.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string_view.h>

#include "bindings.h"
#include "chrono_compute/device/device.h"
#include "chrono_compute/device/runtime.h"
#include "chrono_compute/nanobind/dlpack.h"
#include "chrono_compute/tensor/operations.h"
#include "chrono_compute/util/error.h"

namespace chrono_compute::python {

using namespace nb::literals;

namespace {

using device::CommandQueue;
using tensor::ExportDesc;
using tensor::ImportDesc;
using tensor::Tensor;
using Version = std::pair<int, int>;

constexpr const char* kVersionedName = "dltensor_versioned";
constexpr const char* kUsedVersionedName = "used_dltensor_versioned";
constexpr const char* kUnversionedName = "dltensor";
constexpr const char* kUsedUnversionedName = "used_dltensor";

struct Unversioned {
    DLManagedTensor managed;
    DLManagedTensorVersioned* versioned;
};

void ReleaseUnversioned(DLManagedTensor* managed) {
    auto* wrapper = static_cast<Unversioned*>(managed->manager_ctx);
    wrapper->versioned->deleter(wrapper->versioned);
    delete wrapper;
}

void ReleaseUnusedVersioned(PyObject* capsule) {
    if (PyCapsule_IsValid(capsule, kVersionedName)) {
        auto* managed =
            static_cast<DLManagedTensorVersioned*>(PyCapsule_GetPointer(capsule, kVersionedName));
        managed->deleter(managed);
    }
}

void ReleaseUnusedUnversioned(PyObject* capsule) {
    if (PyCapsule_IsValid(capsule, kUnversionedName)) {
        auto* managed =
            static_cast<DLManagedTensor*>(PyCapsule_GetPointer(capsule, kUnversionedName));
        managed->deleter(managed);
    }
}

template <class Managed>
nb::capsule WrapCapsule(Managed* managed, const char* name, PyCapsule_Destructor release) {
    PyObject* capsule = PyCapsule_New(managed, name, release);
    if (capsule == nullptr) {
        managed->deleter(managed);
        throw nb::python_error();
    }
    return nb::steal<nb::capsule>(capsule);
}

DLManagedTensorVersioned* ExportReleasingGil(CommandQueue& queue, const Tensor& exported,
                                             const ExportDesc& desc) {
    const nb::gil_scoped_release release;
    return tensor::ToDLPack(queue, exported, desc);
}

nb::capsule ExportCapsule(CommandQueue& queue, const Tensor& exported, const ExportDesc& desc) {
    return WrapCapsule(ExportReleasingGil(queue, exported, desc), kVersionedName,
                       ReleaseUnusedVersioned);
}

nb::capsule ExportOnItsQueue(const Tensor& exported, const ExportDesc& desc) {
    return ExportCapsule(device::SelectQueue(exported.Storage()), exported, desc);
}

nb::capsule ExportProtocol(const Tensor& exported, std::optional<int64_t> stream,
                           std::optional<Version> maxVersion, std::optional<DLDevice> dlDevice,
                           std::optional<bool> copy) {
    const Tensor source = copy.value_or(false) ? tensor::Clone(exported) : exported;
    DLManagedTensorVersioned* managed =
        ExportReleasingGil(device::SelectQueue(source.Storage()), source, {stream, dlDevice});
    const bool versioned = maxVersion && maxVersion->first >= DLPACK_MAJOR_VERSION;
    if (versioned) {
        return WrapCapsule(managed, kVersionedName, ReleaseUnusedVersioned);
    }

    auto* wrapper = new Unversioned{{managed->dl_tensor, nullptr, ReleaseUnversioned}, managed};
    wrapper->managed.manager_ctx = wrapper;
    return WrapCapsule(&wrapper->managed, kUnversionedName, ReleaseUnusedUnversioned);
}

template <class Managed>
Managed* ConsumeCapsule(const nb::handle& capsule, const char* name, const char* usedName) {
    auto* managed = static_cast<Managed*>(PyCapsule_GetPointer(capsule.ptr(), name));
    if (managed == nullptr || PyCapsule_SetName(capsule.ptr(), usedName) != 0) {
        throw nb::python_error();
    }
    return managed;
}

Tensor ImportCapsule(device::Device& device, const nb::handle& capsule, const ImportDesc& desc) {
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

nb::object RequestCapsule(const nb::handle& producer) {
    if (!nb::hasattr(producer, "__dlpack__")) {
        throw nb::type_error("from_dlpack takes a DLPack capsule or an object with __dlpack__");
    }
    const nb::object request = producer.attr("__dlpack__");
    try {
        return request("max_version"_a =
                           nb::make_tuple(DLPACK_MAJOR_VERSION, DLPACK_MINOR_VERSION));
    } catch (nb::python_error& error) {
        if (!error.matches(PyExc_TypeError)) {
            throw;
        }
    }
    return request();
}

Tensor ImportSource(device::Device& device, const nb::handle& source, const ImportDesc& desc) {
    if (PyCapsule_CheckExact(source.ptr())) {
        return ImportCapsule(device, source, desc);
    }
    return ImportCapsule(device, RequestCapsule(source), desc);
}

Tensor ImportOnCurrentDevice(const nb::handle& source, const ImportDesc& desc) {
    return ImportSource(device::CurrentDevice(), source, desc);
}

} // namespace

void BindTensorDLPackMethods(nb::class_<Tensor>& tensorClass) {
    tensorClass
        .def("__dlpack__", &ExportProtocol, nb::kw_only(), "stream"_a = nb::none(),
             "max_version"_a = nb::none(), "dl_device"_a = nb::none(), "copy"_a = nb::none(),
             nb::sig("def __dlpack__(self, *, stream: int | None = None, max_version: tuple[int, "
                     "int] | None = None, dl_device: tuple[int, int] | None = None, copy: bool | "
                     "None = None) -> typing_extensions.CapsuleType"))
        .def("__dlpack_device__", &tensor::DLPackDevice);
}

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
    module.def("dlpack_type", &tensor::DLPackType, "dtype"_a);
    module.def("dlpack_device", &tensor::DLPackDevice, "tensor"_a);
    module.def("to_dlpack", &ExportCapsule, "queue"_a, "tensor"_a, "desc"_a = ExportDesc{},
               nb::sig("def to_dlpack(queue: chrono_compute.device.CommandQueue, tensor: Tensor, "
                       "desc: ExportDesc = ...) -> typing_extensions.CapsuleType"));
    module.def("to_dlpack", &ExportOnItsQueue, "tensor"_a, "desc"_a = ExportDesc{},
               nb::sig("def to_dlpack(tensor: Tensor, desc: ExportDesc = ...) -> "
                       "typing_extensions.CapsuleType"));
    module.def("from_dlpack", &ImportSource, "device"_a, "source"_a, "desc"_a = ImportDesc{},
               nb::sig("def from_dlpack(device: chrono_compute.device.Device, source: object, "
                       "desc: ImportDesc = ...) -> Tensor"));
    module.def("from_dlpack", &ImportOnCurrentDevice, "source"_a, "desc"_a = ImportDesc{},
               nb::sig("def from_dlpack(source: object, desc: ImportDesc = ...) -> Tensor"));
}

} // namespace chrono_compute::python
