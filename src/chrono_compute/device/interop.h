// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <array>
#include <cstdint>

#include "chrono_compute/device/adapter.h"

namespace chrono_compute::device {

enum class HandleType : uint32_t { OpaqueFd, OpaqueWin32, DmaBuf, MetalShared };

enum class TextureLayout : uint32_t {
    Undefined,
    General,
    ColorAttachment,
    DepthStencilAttachment,
    ShaderReadOnly,
    TransferSource,
    TransferDestination,
    Present,
};

struct ExportedMemory {
    HandleType handleType = HandleType::OpaqueFd;
    int64_t handle = -1;
    uint64_t size = 0;
    uint64_t offset = 0;
    bool dedicated = false;
    std::array<uint8_t, kUuidBytes> deviceUuid{};
    TextureLayout layout = TextureLayout::Undefined;
};

struct ExportedTimeline {
    HandleType handleType = HandleType::OpaqueFd;
    int64_t handle = -1;
    std::array<uint8_t, kUuidBytes> deviceUuid{};
};

inline constexpr uint32_t kIgnoredQueueFamily = ~0u;

struct TextureHandoff {
    TextureLayout layout = TextureLayout::General;
    uint32_t queueFamily = kIgnoredQueueFamily;
};

} // namespace chrono_compute::device
