// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/tensor/creation.h"

#include <cstdint>
#include <utility>

#include <fmt/format.h>

#include "chrono_compute/device/runtime.h"
#include "chrono_compute/tensor/format.h"
#include "chrono_compute/util/error.h"
#include "geometry.h"

namespace chrono_compute::tensor {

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

} // namespace chrono_compute::tensor
