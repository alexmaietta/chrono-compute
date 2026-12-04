// SPDX-License-Identifier: BSD-3-Clause
#include "geometry.h"

#include <algorithm>
#include <cstdlib>
#include <vector>

#include <fmt/format.h>

#include "chrono_compute/tensor/format.h"
#include "chrono_compute/util/error.h"

namespace chrono_compute::tensor {

void RequireShape(const Axes& shape) {
    if (std::any_of(shape.begin(), shape.end(), [](int64_t size) { return size < 0; })) {
        throw util::Error(fmt::format("tensor shape {} has a negative size", shape));
    }
}

void RequireLayout(const Layout& layout) {
    RequireShape(layout.shape);
    if (layout.strides.size() != layout.shape.size()) {
        throw util::Error(
            fmt::format("a tensor of shape {} has strides {}", layout.shape, layout.strides));
    }
}

int64_t CountElements(const Axes& shape) {
    int64_t elements = 1;
    for (const int64_t size : shape) {
        elements *= size;
    }
    return elements;
}

Axes PackedStrides(const Axes& shape) {
    Axes strides = shape;
    int64_t stride = 1;
    for (size_t axis = shape.size(); axis > 0; --axis) {
        strides[axis - 1] = stride;
        stride *= shape[axis - 1];
    }
    return strides;
}

bool HasPackedStrides(const Axes& shape, const Axes& strides) {
    const Axes packed = PackedStrides(shape);
    for (size_t axis = 0; axis < shape.size(); ++axis) {
        const bool matters = shape[axis] > 1;
        if (matters && strides[axis] != packed[axis]) {
            return false;
        }
    }
    return true;
}

Bounds FindBounds(const Axes& shape, const Axes& strides) {
    Bounds bounds;
    for (size_t axis = 0; axis < shape.size(); ++axis) {
        const int64_t reach = (shape[axis] - 1) * strides[axis];
        if (reach < 0) {
            bounds.lowest += reach;
        } else {
            bounds.highest += reach;
        }
    }
    return bounds;
}

bool StridesOverlap(const Axes& shape, const Axes& strides) {
    std::vector<size_t> axes;
    for (size_t axis = 0; axis < shape.size(); ++axis) {
        if (shape[axis] > 1) {
            axes.push_back(axis);
        }
    }
    const auto distance = [&strides](size_t axis) { return std::abs(strides[axis]); };
    std::sort(axes.begin(), axes.end(),
              [&](size_t first, size_t second) { return distance(first) < distance(second); });

    int64_t covered = 1;
    for (const size_t axis : axes) {
        if (distance(axis) < covered) {
            return true;
        }
        covered += (shape[axis] - 1) * distance(axis);
    }
    return false;
}

std::optional<Axes> FindViewStrides(const Axes& shape, const Axes& strides, const Axes& reshaped) {
    Axes viewStrides = PackedStrides(reshaped);
    if (shape.empty() || CountElements(shape) == 0) {
        return viewStrides;
    }

    int64_t view = int64_t(reshaped.size()) - 1;
    int64_t chunkStride = strides.back();
    int64_t chunkElements = 1;
    int64_t viewElements = 1;
    for (size_t axis = shape.size(); axis > 0; --axis) {
        const size_t current = axis - 1;
        chunkElements *= shape[current];
        const bool chunkEnds =
            current == 0 ||
            (shape[current - 1] != 1 && strides[current - 1] != chunkElements * chunkStride);
        if (!chunkEnds) {
            continue;
        }

        while (view >= 0 && (viewElements < chunkElements || reshaped[size_t(view)] == 1)) {
            viewStrides[size_t(view)] = viewElements * chunkStride;
            viewElements *= reshaped[size_t(view)];
            --view;
        }
        if (viewElements != chunkElements) {
            return std::nullopt;
        }
        if (current > 0) {
            chunkStride = strides[current - 1];
            chunkElements = 1;
            viewElements = 1;
        }
    }
    if (view != -1) {
        return std::nullopt;
    }
    return viewStrides;
}

} // namespace chrono_compute::tensor
