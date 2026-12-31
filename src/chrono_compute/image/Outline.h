// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <optional>

#include "chrono_compute/runtime/array/AnyArray.h"
#include "chrono_compute/runtime/types/Vector.h"

namespace chrono_compute::image {

struct Outline {
    Vec3 color = {1.0f, 0.6f, 0.1f};
    int32_t width = 2;
    int32_t dash_length = 4;
};

struct VisibleIds {
    AnyArray ids;
    Vec2i window_origin = {0, 0};
};

void OutlineIds(
    const AnyArray& ids,
    const AnyArray& outlined,
    const AnyArray& image,
    const Stream& stream,
    const Outline& outline = {},
    const std::optional<VisibleIds>& visible = std::nullopt
);

}  // namespace chrono_compute::image
