// SPDX-License-Identifier: BSD-3-Clause
#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string_view>
#include <vector>

#include <fmt/format.h>

#include "bindings.h"
#include "chrono_compute/device/runtime.h"
#include "chrono_compute/tensor/dlpack.h"
#include "chrono_compute/tensor/operations.h"
#include "chrono_compute/util/error.h"

namespace chrono_compute::python {

using namespace nb::literals;

namespace {

using tensor::DType;
using tensor::Tensor;

constexpr std::string_view kByteOrders = "@=<>!";
constexpr std::string_view kForeignOrders = ">!";
constexpr std::string_view kSignedCodes = "bhilqn";
constexpr std::string_view kUnsignedCodes = "BHILQN";
constexpr std::string_view kFloatCodes = "efd";
constexpr char kBoolCode = '?';

struct HeldBuffer {
    HeldBuffer() = default;
    HeldBuffer(const HeldBuffer&) = delete;
    HeldBuffer& operator=(const HeldBuffer&) = delete;

    ~HeldBuffer() {
        const nb::gil_scoped_acquire acquire;
        PyBuffer_Release(&view);
    }

    Py_buffer view{};
};

struct BorrowedBuffer {
    DLManagedTensorVersioned managed{};
    std::unique_ptr<HeldBuffer> held;
    std::array<int64_t, tensor::kMaxAxes> shape{};
    std::array<int64_t, tensor::kMaxAxes> strides{};
};

std::unique_ptr<HeldBuffer> HoldBuffer(const nb::handle& source) {
    auto held = std::make_unique<HeldBuffer>();
    if (PyObject_GetBuffer(source.ptr(), &held->view, PyBUF_RECORDS_RO) != 0) {
        throw nb::python_error();
    }
    return held;
}

bool MatchesFormat(DType type, char code) {
    if (code == kBoolCode) {
        return type == DType::Bool;
    }
    if (kFloatCodes.find(code) != std::string_view::npos) {
        return tensor::IsFloat(type) && type != DType::BFloat16;
    }
    const bool integer = tensor::IsInteger(type);
    return (kSignedCodes.find(code) != std::string_view::npos && integer &&
            tensor::IsSigned(type)) ||
           (kUnsignedCodes.find(code) != std::string_view::npos && integer &&
            !tensor::IsSigned(type));
}

DType FindFormatType(const Py_buffer& view) {
    std::string_view format = view.format != nullptr ? view.format : "B";
    const bool ordered =
        !format.empty() && kByteOrders.find(format.front()) != std::string_view::npos;
    const bool foreign = ordered && view.itemsize > 1 &&
                         kForeignOrders.find(format.front()) != std::string_view::npos;
    if (ordered) {
        format.remove_prefix(1);
    }

    const bool singleItem = format.size() == 1 && !foreign;
    for (size_t index = 0; index < tensor::kDTypeCount; ++index) {
        const DType type = DType(index);
        if (singleItem && tensor::DTypeBytes(type) == uint64_t(view.itemsize) &&
            MatchesFormat(type, format.front())) {
            return type;
        }
    }
    throw util::UnsupportedError(
        fmt::format("a buffer of {}-byte \"{}\" items has no dtype", view.itemsize, view.format));
}

tensor::Axes FindBufferShape(const Py_buffer& view) {
    tensor::Axes shape;
    for (int axis = 0; axis < view.ndim; ++axis) {
        shape.push_back(view.shape[axis]);
    }
    return shape;
}

void ReleaseBorrowedBuffer(DLManagedTensorVersioned* managed) {
    delete static_cast<BorrowedBuffer*>(managed->manager_ctx);
}

DLManagedTensorVersioned* DescribeBorrowedBuffer(std::unique_ptr<BorrowedBuffer> borrowed) {
    const Py_buffer& view = borrowed->held->view;
    const DType type = FindFormatType(view);
    const tensor::Axes shape = FindBufferShape(view);
    for (size_t axis = 0; axis < shape.size(); ++axis) {
        if (view.strides[axis] % view.itemsize != 0) {
            throw util::UnsupportedError(fmt::format(
                "a buffer steps {} bytes along axis {}, which isn't a whole number of its "
                "{}-byte items",
                view.strides[axis], axis, view.itemsize));
        }
        borrowed->shape[axis] = shape[axis];
        borrowed->strides[axis] = view.strides[axis] / view.itemsize;
    }

    DLManagedTensorVersioned& managed = borrowed->managed;
    managed.version = {DLPACK_MAJOR_VERSION, DLPACK_MINOR_VERSION};
    managed.manager_ctx = borrowed.get();
    managed.deleter = ReleaseBorrowedBuffer;
    managed.flags = view.readonly != 0 ? DLPACK_FLAG_BITMASK_READ_ONLY : 0;
    managed.dl_tensor = {view.buf,
                         {kDLCPU, 0},
                         view.ndim,
                         tensor::DLPackType(type),
                         borrowed->shape.data(),
                         borrowed->strides.data(),
                         0};
    borrowed.release();
    return &managed;
}

Tensor BorrowPythonBuffer(device::Device& device, const nb::handle& memory, tensor::Access access) {
    auto borrowed = std::make_unique<BorrowedBuffer>();
    borrowed->held = HoldBuffer(memory);
    return tensor::FromDLPack(device, DescribeBorrowedBuffer(std::move(borrowed)),
                              {access, tensor::CopyPolicy::Never});
}

Tensor BorrowOnCurrentDevice(const nb::handle& memory, tensor::Access access) {
    return BorrowPythonBuffer(device::CurrentDevice(), memory, access);
}

Tensor UploadOnCurrentDevice(const nb::handle& source) {
    return UploadPythonBuffer(device::CurrentDevice(), source);
}

} // namespace

Tensor UploadPythonBuffer(device::Device& device, const nb::handle& source) {
    const std::unique_ptr<HeldBuffer> held = HoldBuffer(source);
    Py_buffer& view = held->view;
    const DType type = FindFormatType(view);
    const tensor::Axes shape = FindBufferShape(view);
    if (PyBuffer_IsContiguous(&view, 'C') != 0) {
        return tensor::FromHost(device, type,
                                {static_cast<const std::byte*>(view.buf), size_t(view.len)}, shape);
    }

    std::vector<std::byte> packed(size_t(view.len));
    if (PyBuffer_ToContiguous(packed.data(), &view, view.len, 'C') != 0) {
        throw nb::python_error();
    }
    return tensor::FromHost(device, type, packed, shape);
}

void BindTensorBuffers(nb::module_& module) {
    module.def("from_host", &UploadPythonBuffer, "device"_a, "data"_a,
               nb::sig("def from_host(device: chrono_compute.device.Device, data: "
                       "typing_extensions.Buffer) -> Tensor"));
    module.def("from_host", &UploadOnCurrentDevice, "data"_a,
               nb::sig("def from_host(data: typing_extensions.Buffer) -> Tensor"));
    module.def("borrow", &BorrowPythonBuffer, "device"_a, "memory"_a,
               "access"_a = tensor::Access::Write,
               nb::sig("def borrow(device: chrono_compute.device.Device, memory: "
                       "typing_extensions.Buffer, access: chrono_compute.tensor.Access = "
                       "chrono_compute.tensor.Access.WRITE) -> Tensor"));
    module.def(
        "borrow", &BorrowOnCurrentDevice, "memory"_a, "access"_a = tensor::Access::Write,
        nb::sig(
            "def borrow(memory: typing_extensions.Buffer, access: chrono_compute.tensor.Access = "
            "chrono_compute.tensor.Access.WRITE) -> Tensor"));
}

} // namespace chrono_compute::python
