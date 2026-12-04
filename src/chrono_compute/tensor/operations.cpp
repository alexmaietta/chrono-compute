// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/tensor/operations.h"

#include <algorithm>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <utility>

#include <fmt/format.h>

#include "chrono_compute/device/device.h"
#include "chrono_compute/device/runtime.h"
#include "chrono_compute/util/error.h"
#include "chrono_compute_tensor/strided.h"
#include "geometry.h"

namespace chrono_compute::tensor {
namespace {

constexpr uint64_t kMaxWalkThreads = uint64_t(kernels::kWalkThreads) * 65535;

struct CopyPlan {
    Axes shape;
    Axes destinationStrides;
    Axes sourceStrides;
};

CopyPlan MergeAxes(const Tensor& destination, const Tensor& source) {
    CopyPlan plan;
    for (size_t axis = 0; axis < destination.Rank(); ++axis) {
        const int64_t size = destination.Shape()[axis];
        if (size == 1) {
            continue;
        }

        const int64_t to = destination.Strides()[axis];
        const int64_t from = source.Strides()[axis];
        const size_t last = plan.shape.size() - 1;
        const bool joins = !plan.shape.empty() && plan.destinationStrides[last] == to * size &&
                           plan.sourceStrides[last] == from * size;
        if (joins) {
            plan.shape[last] *= size;
            plan.destinationStrides[last] = to;
            plan.sourceStrides[last] = from;
        } else {
            plan.shape.push_back(size);
            plan.destinationStrides.push_back(to);
            plan.sourceStrides.push_back(from);
        }
    }
    if (plan.shape.empty()) {
        return {{1}, {1}, {1}};
    }
    return plan;
}

bool IsByteCopy(const CopyPlan& plan) {
    const int64_t stride = plan.destinationStrides[0];
    return plan.shape.size() == 1 && stride == plan.sourceStrides[0] && std::abs(stride) == 1;
}

const device::EntryPoint<kernels::StridedWalk>& SelectCopyKernel(DType type) {
    switch (DTypeBytes(type)) {
        case 1:
            return kernels::CopyStrided8;
        case 2:
            return kernels::CopyStrided16;
        case 4:
            return kernels::CopyStrided32;
        default:
            return kernels::CopyStrided64;
    }
}

kernels::StridedWalk PlanWalk(const Tensor& destination, const Tensor& source,
                              const CopyPlan& plan) {
    const int64_t sourceBytes = int64_t(DTypeBytes(source.Type()));
    const int64_t destinationBytes = int64_t(DTypeBytes(destination.Type()));
    const size_t axes = plan.shape.size();
    kernels::StridedWalk walk{};
    walk.source = device::Ptr<uint8_t>(source.Address());
    walk.destination = device::Ptr<uint8_t>(destination.Address());
    for (size_t axis = 0; axis < axes; ++axis) {
        walk.sourceStrides[axis] = plan.sourceStrides[axis] * sourceBytes;
        walk.destinationStrides[axis] = plan.destinationStrides[axis] * destinationBytes;
        walk.shape[axis] = uint64_t(plan.shape[axis]);
    }

    walk.axes = uint32_t(axes);
    walk.rowRuns = (walk.shape[axes - 1] + kernels::kWalkRun - 1) / kernels::kWalkRun;
    walk.runs = uint64_t(CountElements(plan.shape)) / walk.shape[axes - 1] * walk.rowRuns;
    walk.threads = std::min(walk.runs, kMaxWalkThreads);
    return walk;
}

void RequireSameDevice(const device::CommandQueue& queue, const Tensor& tensor) {
    if (&tensor.GetDevice() != &queue.GetDevice()) {
        throw util::Error(fmt::format("a {} tensor {} lives on another device than its queue",
                                      tensor.Type(), tensor.Shape()));
    }
}

bool SharesMemory(const Tensor& first, const Tensor& second) {
    const uint64_t firstBegin = first.Storage().Address();
    const uint64_t secondBegin = second.Storage().Address();
    return firstBegin < secondBegin + second.Storage().Bytes() &&
           secondBegin < firstBegin + first.Storage().Bytes();
}

void RequireTransfer(const device::CommandQueue& queue, const Tensor& destination,
                     const Tensor& source) {
    RequireSameDevice(queue, destination);
    RequireSameDevice(queue, source);
    if (destination.Shape() != source.Shape()) {
        throw util::Error(fmt::format("can't move a {} tensor {} into a {} tensor {}",
                                      source.Type(), source.Shape(), destination.Type(),
                                      destination.Shape()));
    }
    if (StridesOverlap(destination.Shape(), destination.Strides())) {
        throw util::Error(fmt::format("can't write into a {} tensor {} with strides {}, whose "
                                      "elements overlap",
                                      destination.Type(), destination.Shape(),
                                      destination.Strides()));
    }
    if (destination.Elements() > 0 && SharesMemory(destination, source)) {
        throw util::Error(fmt::format("can't copy a {} tensor {} into memory it shares",
                                      source.Type(), source.Shape()));
    }
}

Tensor Gather(device::CommandQueue& queue, const Tensor& source) {
    const Tensor packed(queue.Scratch(source.Bytes()), source.Type(), source.Shape());
    Copy(queue, packed, source);
    return packed;
}

bool IsPacked(const Tensor& tensor) {
    return tensor.Elements() == 0 || tensor.IsContiguous();
}

uint32_t RepeatPattern(util::Span<const std::byte> element) {
    uint32_t pattern = 0;
    for (size_t byte = 0; byte < sizeof(pattern); byte += element.size()) {
        std::memcpy(reinterpret_cast<std::byte*>(&pattern) + byte, element.data(), element.size());
    }
    return pattern;
}

} // namespace

Tensor Zeros(device::Device& device, DType type, Axes shape, std::string label) {
    RequireShape(shape);
    const uint64_t bytes = uint64_t(CountElements(shape)) * DTypeBytes(type);
    return Tensor(device.CreateBuffer({bytes, device::MemoryType::Device, std::move(label)})->All(),
                  type, shape);
}

Tensor Zeros(DType type, Axes shape, std::string label) {
    return Zeros(device::CurrentDevice(), type, shape, std::move(label));
}

Tensor ZerosLike(const Tensor& tensor, std::string label) {
    return Zeros(tensor.GetDevice(), tensor.Type(), tensor.Shape(), std::move(label));
}

Tensor FromHost(device::Device& device, DType type, util::Span<const std::byte> bytes, Axes shape,
                std::string label) {
    RequireShape(shape);
    const uint64_t expected = uint64_t(CountElements(shape)) * DTypeBytes(type);
    if (bytes.size() != expected) {
        throw util::Error(fmt::format("a {} tensor {} holds {} bytes, not {}", type, shape,
                                      expected, bytes.size()));
    }
    return Tensor(device.CreateBuffer(bytes, std::move(label))->All(), type, shape);
}

Tensor FromHost(DType type, util::Span<const std::byte> bytes, Axes shape, std::string label) {
    return FromHost(device::CurrentDevice(), type, bytes, shape, std::move(label));
}

Tensor Borrow(device::Device& device, DType type, util::Span<std::byte> memory, Axes shape,
              std::shared_ptr<void> keep) {
    return Borrow(device, type, memory, Layout{shape, PackedStrides(shape)}, std::move(keep));
}

Tensor Borrow(device::Device& device, DType type, util::Span<std::byte> memory, Layout layout,
              std::shared_ptr<void> keep) {
    RequireLayout(layout);
    if (StridesOverlap(layout.shape, layout.strides)) {
        throw util::Error(fmt::format("a borrowed {} tensor {} with strides {} has elements that "
                                      "overlap",
                                      type, layout.shape, layout.strides));
    }
    return Tensor(device.Borrow(memory, std::move(keep))->All(), type, std::move(layout));
}

Tensor Borrow(DType type, util::Span<std::byte> memory, Axes shape, std::shared_ptr<void> keep) {
    return Borrow(device::CurrentDevice(), type, memory, shape, std::move(keep));
}

Tensor Borrow(DType type, util::Span<std::byte> memory, Layout layout, std::shared_ptr<void> keep) {
    return Borrow(device::CurrentDevice(), type, memory, std::move(layout), std::move(keep));
}

device::Operation Write(device::CommandQueue& queue, const Tensor& destination,
                        util::Span<const std::byte> bytes) {
    if (bytes.size() != destination.Bytes()) {
        throw util::Error(fmt::format("writing {} bytes into a {} tensor {} of {} bytes",
                                      bytes.size(), destination.Type(), destination.Shape(),
                                      destination.Bytes()));
    }
    if (IsPacked(destination)) {
        return queue.Write(destination.Storage(), bytes);
    }
    return Copy(queue, destination,
                Tensor(queue.Upload(bytes), destination.Type(), destination.Shape()));
}

device::Operation Write(const Tensor& destination, util::Span<const std::byte> bytes) {
    return Write(device::SelectQueue(destination.Storage()), destination, bytes);
}

device::Download ReadAsync(device::CommandQueue& queue, const Tensor& source) {
    if (IsPacked(source)) {
        return queue.ReadAsync(source.Storage());
    }
    return queue.ReadAsync(Gather(queue, source).Storage());
}

device::Download ReadAsync(const Tensor& source) {
    return ReadAsync(device::SelectQueue(source.Storage()), source);
}

device::Operation ReadAsync(device::CommandQueue& queue, const Tensor& source,
                            util::Span<std::byte> destination) {
    if (IsPacked(source)) {
        return queue.ReadAsync(source.Storage(), destination);
    }
    return queue.ReadAsync(Gather(queue, source).Storage(), destination);
}

device::Operation ReadAsync(const Tensor& source, util::Span<std::byte> destination) {
    return ReadAsync(device::SelectQueue(source.Storage()), source, destination);
}

device::Operation Copy(device::CommandQueue& queue, const Tensor& destination,
                       const Tensor& source) {
    RequireTransfer(queue, destination, source);
    if (destination.Type() != source.Type()) {
        throw util::Error(fmt::format("can't copy a {} tensor into a {} tensor, so Convert it",
                                      source.Type(), destination.Type()));
    }
    if (destination.Elements() == 0) {
        return queue.Mark();
    }

    const CopyPlan plan = MergeAxes(destination, source);
    if (IsByteCopy(plan)) {
        return queue.Copy(destination.Storage(), source.Storage());
    }
    const kernels::StridedWalk walk = PlanWalk(destination, source, plan);
    return queue.Launch(SelectCopyKernel(destination.Type()), device::Threads(walk.threads), walk);
}

device::Operation Copy(const Tensor& destination, const Tensor& source) {
    return Copy(device::SelectQueue(destination.Storage()), destination, source);
}

device::Operation Fill(device::CommandQueue& queue, const Tensor& destination,
                       util::Span<const std::byte> element) {
    const size_t elementBytes = DTypeBytes(destination.Type());
    if (element.size() != elementBytes) {
        throw util::Error(fmt::format("filling a {} tensor {} with a {}-byte value",
                                      destination.Type(), destination.Shape(), element.size()));
    }

    const bool patterned = destination.IsContiguous() && sizeof(uint32_t) % elementBytes == 0 &&
                           destination.Address() % sizeof(uint32_t) == 0 &&
                           destination.Bytes() % sizeof(uint32_t) == 0;
    if (patterned) {
        RequireSameDevice(queue, destination);
        return queue.Fill(destination.Storage(), RepeatPattern(element));
    }

    const Tensor value(queue.Upload(element), destination.Type(), Axes{});
    return Copy(queue, destination, value.Broadcast(destination.Shape()));
}

device::Operation Fill(const Tensor& destination, util::Span<const std::byte> element) {
    return Fill(device::SelectQueue(destination.Storage()), destination, element);
}

device::Operation Convert(device::CommandQueue& queue, const Tensor& destination,
                          const Tensor& source) {
    if (destination.Type() == source.Type()) {
        return Copy(queue, destination, source);
    }
    RequireTransfer(queue, destination, source);
    if (destination.Elements() == 0) {
        return queue.Mark();
    }

    kernels::ConvertParams params{};
    params.walk = PlanWalk(destination, source, MergeAxes(destination, source));
    params.sourceType = source.Type();
    params.destinationType = destination.Type();
    return queue.Launch(kernels::ConvertStrided, device::Threads(params.walk.threads), params);
}

device::Operation Convert(const Tensor& destination, const Tensor& source) {
    return Convert(device::SelectQueue(destination.Storage()), destination, source);
}

Tensor AsType(device::CommandQueue& queue, const Tensor& source, DType type) {
    const Tensor converted = Zeros(queue.GetDevice(), type, source.Shape());
    Convert(queue, converted, source);
    return converted;
}

Tensor AsType(const Tensor& source, DType type) {
    return AsType(device::SelectQueue(source.Storage()), source, type);
}

Tensor Contiguous(device::CommandQueue& queue, const Tensor& source) {
    if (source.IsContiguous()) {
        return source;
    }
    return Clone(queue, source);
}

Tensor Contiguous(const Tensor& source) {
    return Contiguous(device::SelectQueue(source.Storage()), source);
}

Tensor Clone(device::CommandQueue& queue, const Tensor& source) {
    const Tensor copy = Zeros(queue.GetDevice(), source.Type(), source.Shape());
    Copy(queue, copy, source);
    return copy;
}

Tensor Clone(const Tensor& source) {
    return Clone(device::SelectQueue(source.Storage()), source);
}

} // namespace chrono_compute::tensor
