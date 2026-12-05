// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstdint>
#include <variant>

#include "chrono_compute/device/memory/buffer.h"
#include "chrono_compute/device/memory/texture.h"
#include "chrono_compute/device/ref.h"

namespace chrono_compute::device {

enum class AccessMode : uint32_t { Read, Write };

enum class Stages : uint32_t {
    None = 0,
    Transfer = 1u << 0,
    Compute = 1u << 1,
    AccelBuild = 1u << 2,
    RayTracing = 1u << 3,
    Vertex = 1u << 4,
    Fragment = 1u << 5,
    Host = 1u << 6,
};

constexpr Stages operator|(Stages left, Stages right) {
    return Stages(uint32_t(left) | uint32_t(right));
}

constexpr Stages& operator|=(Stages& left, Stages right) {
    return left = left | right;
}

constexpr bool Includes(Stages stages, Stages stage) {
    return (uint32_t(stages) & uint32_t(stage)) != 0;
}

struct TextureRange {
    Ref<Texture> texture;
    TextureView view;
};

struct Access {
    std::variant<BufferRange, TextureRange> range;
    AccessMode mode = AccessMode::Read;
};

} // namespace chrono_compute::device
