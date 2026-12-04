// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/tensor/dlpack.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "chrono_compute/device/device.h"
#include "chrono_compute/device/runtime.h"
#include "chrono_compute/tensor/operations.h"
#include "chrono_compute/util/error.h"
#include "geometry.h"

namespace chrono_compute::tensor {
namespace {

constexpr uint64_t kNoFlags = 0;

struct BackendReach {
    DLDevice native;
    std::vector<int32_t> borrowable;
};

BackendReach DescribeBackend(const device::Device& device) {
    const device::Backend backend = device.Adapter().backend;
    switch (backend) {
        case device::Backend::Cpu:
            return {{kDLCPU, 0}, {kDLCPU, kDLCUDAHost, kDLROCMHost, kDLCUDAManaged}};
    }
    throw util::UnsupportedError(
        fmt::format("DLPack has no mapping for the {} backend", device::BackendName(backend)));
}

DLDataType DescribeType(DType type) {
    const auto bits = static_cast<uint8_t>(DTypeBytes(type) * 8);
    if (type == DType::Bool) {
        return {kDLBool, bits, 1};
    }
    if (type == DType::BFloat16) {
        return {kDLBfloat, bits, 1};
    }
    if (IsFloat(type)) {
        return {kDLFloat, bits, 1};
    }
    return {static_cast<uint8_t>(IsSigned(type) ? kDLInt : kDLUInt), bits, 1};
}

std::optional<DType> FindType(DLDataType type) {
    for (size_t index = 0; index < kDTypeCount; ++index) {
        const DLDataType candidate = DescribeType(DType(index));
        if (candidate.code == type.code && candidate.bits == type.bits) {
            return DType(index);
        }
    }
    return std::nullopt;
}

struct ExportContext {
    DLManagedTensorVersioned managed;
    Tensor tensor;
    std::array<int64_t, kMaxAxes> shape;
    std::array<int64_t, kMaxAxes> strides;
};

void DeleteExport(DLManagedTensorVersioned* managed) {
    delete static_cast<ExportContext*>(managed->manager_ctx);
}

void OrderExport(device::CommandQueue& queue, std::optional<int64_t> stream, DLDevice device) {
    if (!stream) {
        queue.WaitIdle();
        return;
    }
    if (*stream != kUnorderedStream && device.device_type == kDLCPU) {
        throw util::UnsupportedError(fmt::format("a {} export takes no stream, so pass none or {}",
                                                 device, kUnorderedStream));
    }
}

struct SourceLayout {
    DType type;
    Axes shape;
    Axes strides;
};

SourceLayout ReadLayout(const DLTensor& source) {
    const std::optional<DType> type = FindType(source.dtype);
    if (!type) {
        throw util::UnsupportedError(fmt::format("DLPack type code {} with {} bits has no dtype",
                                                 source.dtype.code, source.dtype.bits));
    }
    const int64_t lanes = source.dtype.lanes;
    const size_t lanesAxes = lanes > 1 ? 1 : 0;
    if (source.ndim < 0 || size_t(source.ndim) + lanesAxes > kMaxAxes) {
        throw util::Error(fmt::format("a DLPack tensor with {} axes and {} lanes has more than {} "
                                      "axes",
                                      source.ndim, lanes, kMaxAxes));
    }

    const size_t rank = size_t(source.ndim);
    SourceLayout layout{*type, Axes(util::Span<const int64_t>(source.shape, rank)), {}};
    layout.strides = source.strides != nullptr
                         ? Axes(util::Span<const int64_t>(source.strides, rank))
                         : PackedStrides(layout.shape);
    if (lanesAxes > 0) {
        for (int64_t& stride : layout.strides) {
            stride *= lanes;
        }
        layout.shape.push_back(lanes);
        layout.strides.push_back(1);
    }
    return layout;
}

std::optional<std::string> FindRefusal(const DLTensor& source, const SourceLayout& layout,
                                       uint64_t flags, Access access) {
    const uintptr_t first = reinterpret_cast<uintptr_t>(source.data) + source.byte_offset;
    const bool aligned = first % DTypeBytes(layout.type) == 0;
    const bool readOnly = (flags & DLPACK_FLAG_BITMASK_READ_ONLY) != 0;
    const bool writing = access == Access::Write;
    if (!aligned) {
        return fmt::format("a {} tensor from {} isn't aligned to its elements, so import it with "
                           "CopyPolicy::IfNeeded",
                           layout.type, source.device);
    }
    if (writing && readOnly) {
        return fmt::format("a read-only {} tensor from {} can't be imported for writing, so import "
                           "it with Access::Read or CopyPolicy::IfNeeded",
                           layout.type, source.device);
    }
    if (writing && StridesOverlap(layout.shape, layout.strides)) {
        return fmt::format("a {} tensor {} with strides {} from {} has elements that overlap, so "
                           "import it with Access::Read or CopyPolicy::IfNeeded",
                           layout.type, layout.shape, layout.strides, source.device);
    }
    return std::nullopt;
}

Layout SplitIntoBytes(const Layout& layout, int64_t elementBytes) {
    Layout bytes{layout.shape, layout.strides, layout.origin * elementBytes};
    for (int64_t& stride : bytes.strides) {
        stride *= elementBytes;
    }
    bytes.shape.push_back(elementBytes);
    bytes.strides.push_back(1);
    return bytes;
}

Tensor CopyImport(device::Device& device, const device::BufferRange& memory, DType type,
                  const Layout& layout) {
    const int64_t elementBytes = int64_t(DTypeBytes(type));
    const Tensor copy = Zeros(device, type, layout.shape);
    if (memory.Address() % uint64_t(elementBytes) == 0) {
        Copy(copy, Tensor(memory, type, layout)).Wait();
        return copy;
    }

    Axes byteShape = layout.shape;
    byteShape.push_back(elementBytes);
    Copy(Tensor(copy.Storage(), DType::UInt8, byteShape),
         Tensor(memory, DType::UInt8, SplitIntoBytes(layout, elementBytes)))
        .Wait();
    return copy;
}

Tensor Import(device::Device& device, const DLTensor& source, uint64_t flags,
              const ImportDesc& desc, std::shared_ptr<void> keep) {
    const BackendReach reach = DescribeBackend(device);
    const bool reachable = std::find(reach.borrowable.begin(), reach.borrowable.end(),
                                     source.device.device_type) != reach.borrowable.end();
    if (!reachable) {
        throw util::UnsupportedError(fmt::format("a {} device can't reach memory on {}",
                                                 device::BackendName(device.Adapter().backend),
                                                 source.device));
    }

    const SourceLayout layout = ReadLayout(source);
    if (CountElements(layout.shape) == 0) {
        return Zeros(device, layout.type, layout.shape);
    }

    const int64_t elementBytes = int64_t(DTypeBytes(layout.type));
    const Bounds bounds = FindBounds(layout.shape, layout.strides);
    std::byte* first = static_cast<std::byte*>(source.data) + source.byte_offset;
    const util::Span<std::byte> memory(first + bounds.lowest * elementBytes,
                                       size_t((bounds.highest - bounds.lowest + 1) * elementBytes));
    const Layout borrowed{layout.shape, layout.strides, -bounds.lowest};

    const std::optional<std::string> refusal = FindRefusal(source, layout, flags, desc.access);
    const bool copies =
        desc.copy == CopyPolicy::Always || (refusal && desc.copy == CopyPolicy::IfNeeded);
    if (refusal && !copies) {
        throw util::Error(*refusal);
    }

    const device::BufferRange storage = device.Borrow(memory, std::move(keep))->All();
    if (copies) {
        return CopyImport(device, storage, layout.type, borrowed);
    }
    return Tensor(storage, layout.type, borrowed);
}

template <class Managed> std::shared_ptr<void> TakeOwnership(Managed* managed) {
    return std::shared_ptr<void>(managed, [](void* owned) {
        auto* released = static_cast<Managed*>(owned);
        if (released->deleter != nullptr) {
            released->deleter(released);
        }
    });
}

} // namespace

std::string_view DLDeviceTypeName(int32_t type) {
    switch (type) {
        case kDLCPU:
            return "kDLCPU";
        case kDLCUDA:
            return "kDLCUDA";
        case kDLCUDAHost:
            return "kDLCUDAHost";
        case kDLOpenCL:
            return "kDLOpenCL";
        case kDLVulkan:
            return "kDLVulkan";
        case kDLMetal:
            return "kDLMetal";
        case kDLVPI:
            return "kDLVPI";
        case kDLROCM:
            return "kDLROCM";
        case kDLROCMHost:
            return "kDLROCMHost";
        case kDLExtDev:
            return "kDLExtDev";
        case kDLCUDAManaged:
            return "kDLCUDAManaged";
        case kDLOneAPI:
            return "kDLOneAPI";
        case kDLWebGPU:
            return "kDLWebGPU";
        case kDLHexagon:
            return "kDLHexagon";
        default:
            return "an unknown device type";
    }
}

DLDevice DLPackDevice(const Tensor& tensor) {
    return DescribeBackend(tensor.GetDevice()).native;
}

DLManagedTensorVersioned* ToDLPack(device::CommandQueue& queue, const Tensor& tensor,
                                   const ExportDesc& desc) {
    const DLDevice native = DLPackDevice(tensor);
    const bool otherDevice = desc.device && (desc.device->device_type != native.device_type ||
                                             desc.device->device_id != native.device_id);
    if (otherDevice) {
        throw util::UnsupportedError(
            fmt::format("a tensor on {} can't be exported as {}", native, *desc.device));
    }
    OrderExport(queue, desc.stream, native);

    auto context = std::make_unique<ExportContext>(ExportContext{{}, tensor, {}, {}});
    std::copy(tensor.Shape().begin(), tensor.Shape().end(), context->shape.begin());
    std::copy(tensor.Strides().begin(), tensor.Strides().end(), context->strides.begin());
    const bool empty = tensor.Elements() == 0;
    const uint64_t base = tensor.Storage().Address();

    DLManagedTensorVersioned& managed = context->managed;
    managed.version = {DLPACK_MAJOR_VERSION, DLPACK_MINOR_VERSION};
    managed.manager_ctx = context.get();
    managed.deleter = DeleteExport;
    managed.flags = 0;
    managed.dl_tensor.data = empty ? nullptr : reinterpret_cast<void*>(uintptr_t(base));
    managed.dl_tensor.device = native;
    managed.dl_tensor.ndim = int32_t(tensor.Rank());
    managed.dl_tensor.dtype = DescribeType(tensor.Type());
    managed.dl_tensor.shape = context->shape.data();
    managed.dl_tensor.strides = context->strides.data();
    managed.dl_tensor.byte_offset = empty ? 0 : tensor.Address() - base;
    return &context.release()->managed;
}

DLManagedTensorVersioned* ToDLPack(const Tensor& tensor, const ExportDesc& desc) {
    return ToDLPack(device::SelectQueue(tensor.Storage()), tensor, desc);
}

Tensor FromDLPack(device::Device& device, DLManagedTensorVersioned* managed,
                  const ImportDesc& desc) {
    std::shared_ptr<void> keep = TakeOwnership(managed);
    if (managed->version.major != DLPACK_MAJOR_VERSION) {
        throw util::UnsupportedError(fmt::format("a DLPack {}.{} tensor needs a {}.x consumer",
                                                 managed->version.major, managed->version.minor,
                                                 DLPACK_MAJOR_VERSION));
    }
    return Import(device, managed->dl_tensor, managed->flags, desc, std::move(keep));
}

Tensor FromDLPack(DLManagedTensorVersioned* managed, const ImportDesc& desc) {
    return FromDLPack(device::CurrentDevice(), managed, desc);
}

Tensor FromDLPack(device::Device& device, DLManagedTensor* managed, const ImportDesc& desc) {
    std::shared_ptr<void> keep = TakeOwnership(managed);
    return Import(device, managed->dl_tensor, kNoFlags, desc, std::move(keep));
}

Tensor FromDLPack(DLManagedTensor* managed, const ImportDesc& desc) {
    return FromDLPack(device::CurrentDevice(), managed, desc);
}

} // namespace chrono_compute::tensor
