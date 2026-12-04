// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstdint>
#include <optional>

#include "chrono_compute/tensor/axes.h"
#include "chrono_compute/tensor/layout.h"

namespace chrono_compute::tensor {

struct Bounds {
    int64_t lowest = 0;
    int64_t highest = 0;
};

void RequireShape(const Axes& shape);

void RequireLayout(const Layout& layout);

int64_t CountElements(const Axes& shape);

Axes PackedStrides(const Axes& shape);

bool HasPackedStrides(const Axes& shape, const Axes& strides);

Bounds FindBounds(const Axes& shape, const Axes& strides);

bool StridesOverlap(const Axes& shape, const Axes& strides);

std::optional<Axes> FindViewStrides(const Axes& shape, const Axes& strides, const Axes& reshaped);

} // namespace chrono_compute::tensor
