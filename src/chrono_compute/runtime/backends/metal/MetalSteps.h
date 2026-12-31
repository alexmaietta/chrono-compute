// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <variant>
#include <vector>

#include "chrono_compute/runtime/backends/ICommandList.h"
#include "chrono_compute/runtime/backends/IRayTracing.h"
#include "chrono_compute/runtime/backends/metal/MetalContext.h"
#include "chrono_compute/runtime/backends/metal/MetalGraphicsPipeline.h"
#include "chrono_compute/runtime/backends/metal/MetalKernel.h"
#include "chrono_compute/runtime/backends/metal/MetalTexture.h"
#include "chrono_compute/runtime/backends/metal/MetalTimestamp.h"

namespace chrono_compute {

struct MetalCopy {
    const MTL::Buffer& source;
    size_t source_offset;
    const MTL::Buffer& target;
    size_t target_offset;
    size_t size;
};

struct MetalZeroFill {
    const MTL::Buffer& target;
};

struct MetalTextureWrite {
    const MetalTexture& target;
    std::vector<MetalRegionCopy> copies;
};

struct MetalTextureRead {
    const MetalTexture& source;
    MetalRegionCopy copy;
};

struct MetalTextureCopy {
    const MTL::Texture& source;
    const MTL::Texture& target;
};

struct MetalLaunch {
    const MetalKernel& kernel;
    std::array<uint32_t, 3> group_count;
    size_t parameters;
    std::optional<size_t> gated_dispatch;
    std::optional<uint64_t> indirect_group_count;
    DispatchOrder order = DispatchOrder::AfterPrevious;
};

struct MetalGate {
    const MetalKernel& kernel;
    uint64_t predicate;
    size_t first_dispatch;
    size_t dispatch_count;
    size_t parameters;
};

struct MetalDraw {
    const MetalRenderPipeline& pipeline;
    size_t parameters;
    uint32_t vertex_count;
    std::optional<PixelRect> scissor;
};

struct MetalRenderPass {
    const MTL::Texture& target;
    std::optional<std::array<float, 4>> clear_color;
    std::vector<MetalDraw> draws;
};

struct MetalStructureBuild {
    const MTL::AccelerationStructure& target;
    NS::SharedPtr<MTL4::AccelerationStructureDescriptor> inputs;
    MTL4::BufferRange scratch;
    AccelerationStructureBuildMode mode;
};

struct MetalStructureBuilds {
    std::vector<MetalLaunch> preparations;
    std::vector<MetalStructureBuild> builds;
};

struct MetalStructureCopy {
    const MTL::AccelerationStructure& source;
    const MTL::AccelerationStructure& target;
    AccelerationStructureCopyMode mode;
};

struct MetalCompactedSizeWrite {
    const MTL::AccelerationStructure& source;
    MTL4::BufferRange target;
};

struct MetalTimeRecord {
    MetalTimestamp& timestamp;
};

struct MetalLabelBegin {
    std::string name;
};

struct MetalLabelEnd {};

using MetalStep = std::variant<
    MetalCopy,
    MetalZeroFill,
    MetalTextureWrite,
    MetalTextureRead,
    MetalTextureCopy,
    MetalLaunch,
    MetalGate,
    MetalRenderPass,
    MetalStructureBuilds,
    MetalStructureCopy,
    MetalCompactedSizeWrite,
    MetalTimeRecord,
    MetalLabelBegin,
    MetalLabelEnd>;

}  // namespace chrono_compute
