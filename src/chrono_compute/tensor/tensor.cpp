// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/tensor/tensor.h"

#include <algorithm>
#include <cstdint>
#include <limits>
#include <numeric>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <fmt/format.h>

#include "chrono_compute/util/error.h"
#include "geometry.h"

namespace chrono_compute::tensor {
namespace {

std::string Describe(DType type, const Layout& layout) {
    return fmt::format("{} tensor {} with strides {}", type, layout.shape, layout.strides);
}

Axes RemoveAxis(const Axes& values, size_t removed) {
    Axes kept;
    for (size_t axis = 0; axis < values.size(); ++axis) {
        if (axis != removed) {
            kept.push_back(values[axis]);
        }
    }
    return kept;
}

} // namespace

void RequireAxisCount(size_t count) {
    if (count > kMaxAxes) {
        throw util::Error(fmt::format("a tensor has at most {} axes, not {}", kMaxAxes, count));
    }
}

Tensor::Tensor(const device::BufferRange& storage, DType type, Axes shape)
    : Tensor(storage, type, Layout{shape, PackedStrides(shape)}) {}

Tensor::Tensor(const device::BufferRange& storage, DType type, Layout layout)
    : m_storage(storage), m_type(type), m_layout(std::move(layout)) {
    RequireLayout(m_layout);
    FitStorage();
}

DType Tensor::Type() const {
    return m_type;
}

const Axes& Tensor::Shape() const {
    return m_layout.shape;
}

const Axes& Tensor::Strides() const {
    return m_layout.strides;
}

size_t Tensor::Rank() const {
    return m_layout.shape.size();
}

int64_t Tensor::Elements() const {
    return CountElements(m_layout.shape);
}

uint64_t Tensor::Bytes() const {
    return uint64_t(Elements()) * DTypeBytes(m_type);
}

uint64_t Tensor::Address() const {
    return m_storage.Address() + uint64_t(m_layout.origin) * DTypeBytes(m_type);
}

bool Tensor::IsContiguous() const {
    return HasPackedStrides(m_layout.shape, m_layout.strides);
}

const device::BufferRange& Tensor::Storage() const {
    return m_storage;
}

device::Device& Tensor::GetDevice() const {
    return m_storage.GetBuffer().GetDevice();
}

Tensor Tensor::Select(size_t axis, int64_t index) const {
    RequireAxis(axis);
    if (index < 0 || index >= m_layout.shape[axis]) {
        throw util::Error(fmt::format("index {} is outside axis {} of a {}", index, axis,
                                      Describe(m_type, m_layout)));
    }

    Layout selected{RemoveAxis(m_layout.shape, axis), RemoveAxis(m_layout.strides, axis),
                    m_layout.origin + index * m_layout.strides[axis]};
    return Tensor(m_storage, m_type, std::move(selected));
}

Tensor Tensor::Slice(size_t axis, int64_t begin, int64_t end, int64_t step) const {
    RequireAxis(axis);
    const int64_t size = m_layout.shape[axis];
    const bool forward = step > 0 && 0 <= begin && begin <= end && end <= size;
    const bool backward = step < 0 && -1 <= end && end <= begin && begin < size;
    if (!forward && !backward) {
        throw util::Error(fmt::format("slice from {} to {} by {} doesn't fit axis {} of a {}",
                                      begin, end, step, axis, Describe(m_type, m_layout)));
    }

    const int64_t distance = forward ? end - begin : begin - end;
    const int64_t pace = forward ? step : -step;
    Layout sliced = m_layout;
    sliced.shape[axis] = (distance + pace - 1) / pace;
    sliced.strides[axis] *= step;
    if (sliced.shape[axis] > 0) {
        sliced.origin += begin * m_layout.strides[axis];
    }
    return Tensor(m_storage, m_type, std::move(sliced));
}

Tensor Tensor::Reshape(Axes shape) const {
    RequireShape(shape);
    if (CountElements(shape) != Elements()) {
        throw util::Error(
            fmt::format("a {} can't take shape {}", Describe(m_type, m_layout), shape));
    }

    const std::optional<Axes> strides = FindViewStrides(m_layout.shape, m_layout.strides, shape);
    if (!strides) {
        throw util::Error(fmt::format("a {} can't be viewed as shape {}, so make it Contiguous "
                                      "first",
                                      Describe(m_type, m_layout), shape));
    }
    return Tensor(m_storage, m_type, Layout{shape, *strides, m_layout.origin});
}

Tensor Tensor::Permute(util::Span<const size_t> order) const {
    std::vector<size_t> sorted(order.begin(), order.end());
    std::sort(sorted.begin(), sorted.end());
    std::vector<size_t> identity(Rank());
    std::iota(identity.begin(), identity.end(), size_t(0));
    if (sorted != identity) {
        throw util::Error(fmt::format("[{}] doesn't reorder the axes of a {}",
                                      fmt::join(order, ", "), Describe(m_type, m_layout)));
    }

    Layout permuted{{}, {}, m_layout.origin};
    for (const size_t axis : order) {
        permuted.shape.push_back(m_layout.shape[axis]);
        permuted.strides.push_back(m_layout.strides[axis]);
    }
    return Tensor(m_storage, m_type, std::move(permuted));
}

Tensor Tensor::Broadcast(Axes shape) const {
    RequireShape(shape);
    if (shape.size() < Rank()) {
        throw util::Error(
            fmt::format("a {} can't broadcast to shape {}", Describe(m_type, m_layout), shape));
    }

    const size_t added = shape.size() - Rank();
    Axes strides = shape;
    for (size_t axis = 0; axis < shape.size(); ++axis) {
        const bool kept = axis >= added && m_layout.shape[axis - added] == shape[axis];
        const bool spread = axis < added || m_layout.shape[axis - added] == 1;
        if (!kept && !spread) {
            throw util::Error(fmt::format("axis {} of a {} can't broadcast to shape {}",
                                          axis - added, Describe(m_type, m_layout), shape));
        }
        strides[axis] = kept ? m_layout.strides[axis - added] : 0;
    }
    return Tensor(m_storage, m_type, Layout{shape, strides, m_layout.origin});
}

Tensor Tensor::Reinterpret(DType type) const {
    const int64_t from = int64_t(DTypeBytes(m_type));
    const int64_t to = int64_t(DTypeBytes(type));
    if (from == to) {
        return Tensor(m_storage, type, m_layout);
    }

    const size_t last = Rank() - 1;
    const bool packedLast =
        Rank() > 0 && (m_layout.shape[last] <= 1 || m_layout.strides[last] == 1);
    Layout bytes = m_layout;
    if (packedLast) {
        bytes.shape[last] *= from;
        bytes.strides[last] = to;
        bytes.origin *= from;
        std::for_each(bytes.strides.begin(), bytes.strides.begin() + last,
                      [from](int64_t& stride) { stride *= from; });
    }
    const auto divides = [to](int64_t value) { return value % to == 0; };
    const bool fits = packedLast && divides(bytes.shape[last]) && divides(bytes.origin) &&
                      std::all_of(bytes.strides.begin(), bytes.strides.end(), divides);
    if (!fits) {
        throw util::Error(fmt::format("a {} can't be reinterpreted as {}, which needs a packed "
                                      "last axis and strides that divide into {}-byte elements",
                                      Describe(m_type, m_layout), type, to));
    }

    bytes.shape[last] /= to;
    bytes.origin /= to;
    std::for_each(bytes.strides.begin(), bytes.strides.end(),
                  [to](int64_t& stride) { stride /= to; });
    return Tensor(m_storage, type, std::move(bytes));
}

void Tensor::RequireElement(DType type, uint32_t lanes) const {
    const bool lanesFit = lanes == 1 || (Rank() > 0 && m_layout.shape.back() == lanes &&
                                         m_layout.strides.back() == 1);
    if (m_type != type || !lanesFit) {
        throw util::Error(fmt::format("a {} doesn't hold {} lanes of {}",
                                      Describe(m_type, m_layout), lanes, type));
    }
}

void Tensor::FitStorage() {
    const int64_t elementBytes = int64_t(DTypeBytes(m_type));
    if (Elements() == 0) {
        m_storage = m_storage.Slice(0, 0);
        m_layout.origin = 0;
        return;
    }

    const Bounds bounds = FindBounds(m_layout.shape, m_layout.strides);
    const int64_t first = m_layout.origin + bounds.lowest;
    const int64_t last = m_layout.origin + bounds.highest;
    const int64_t capacity = int64_t(m_storage.Bytes()) / elementBytes;
    if (first < 0 || last >= capacity) {
        throw util::Error(fmt::format("a {} at element {} reaches elements {} to {} of a {}-byte "
                                      "storage",
                                      Describe(m_type, m_layout), m_layout.origin, first, last,
                                      m_storage.Bytes()));
    }

    m_storage = m_storage.Slice(uint64_t(first * elementBytes),
                                uint64_t((last - first + 1) * elementBytes));
    m_layout.origin -= first;
    if (m_storage.Address() % uint64_t(elementBytes) != 0) {
        throw util::Error(fmt::format("a {} at {:#x} isn't aligned to its {}-byte elements",
                                      Describe(m_type, m_layout), m_storage.Address(),
                                      elementBytes));
    }
}

void Tensor::RequireAxis(size_t axis) const {
    if (axis >= Rank()) {
        throw util::Error(fmt::format("axis {} is outside a {}", axis, Describe(m_type, m_layout)));
    }
}

Layout Tensor::ViewLayout(const ViewElement& element, size_t rank) const {
    if (Rank() != rank + element.lanesAxes) {
        throw util::Error(fmt::format("a rank-{} view of {}-byte values needs a tensor with {} "
                                      "axes, not a {}",
                                      rank, element.bytes, rank + element.lanesAxes,
                                      Describe(m_type, m_layout)));
    }
    if (element.lanesAxes > 0 && m_layout.strides.back() != 1) {
        throw util::Error(fmt::format("a {} needs a packed last axis to hold {}-byte values",
                                      Describe(m_type, m_layout), element.bytes));
    }
    if (Address() % element.alignment != 0) {
        throw util::Error(fmt::format("a view of a {} at {:#x} isn't aligned to {} bytes",
                                      Describe(m_type, m_layout), Address(), element.alignment));
    }

    const int64_t elementBytes = int64_t(DTypeBytes(m_type));
    const int64_t valueBytes = int64_t(element.bytes);
    Layout view;
    for (size_t axis = 0; axis < rank; ++axis) {
        const int64_t strideBytes = m_layout.strides[axis] * elementBytes;
        if (strideBytes % valueBytes != 0) {
            throw util::Error(fmt::format("a {} steps {} bytes along axis {}, which isn't a whole "
                                          "number of {}-byte values, so make it Contiguous",
                                          Describe(m_type, m_layout), strideBytes, axis,
                                          valueBytes));
        }
        if (m_layout.shape[axis] > int64_t(std::numeric_limits<uint32_t>::max())) {
            throw util::Error(fmt::format("a {} is too long along axis {} for a view's 32-bit "
                                          "indices",
                                          Describe(m_type, m_layout), axis));
        }
        view.shape.push_back(m_layout.shape[axis]);
        view.strides.push_back(strideBytes / valueBytes);
    }
    return view;
}

void Tensor::RequireRecords(size_t bytes) const {
    const bool records =
        Rank() > 0 && uint64_t(m_layout.shape.back()) * DTypeBytes(m_type) == bytes;
    if (!records) {
        throw util::Error(fmt::format("a {} doesn't hold {}-byte records, which need a last axis "
                                      "of {} bytes",
                                      Describe(m_type, m_layout), bytes, bytes));
    }
}

void Tensor::RequireFlat(size_t alignment) const {
    if (!IsContiguous()) {
        throw util::Error(fmt::format("a pointer to a {} needs packed strides, so pass a "
                                      "TensorView for strided access",
                                      Describe(m_type, m_layout)));
    }
    if (Address() % alignment != 0) {
        throw util::Error(fmt::format("a pointer to a {} at {:#x} isn't aligned to {} bytes",
                                      Describe(m_type, m_layout), Address(), alignment));
    }
}

} // namespace chrono_compute::tensor
