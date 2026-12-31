// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "chrono_compute/runtime/backends/IBuffer.h"
#include "chrono_compute/runtime/backends/ICommandList.h"

namespace chrono_compute {

enum class AccelerationStructureBuildPreference { FastTrace, FastBuild };

struct AccelerationStructureBuildOptions {
    AccelerationStructureBuildPreference preference =
        AccelerationStructureBuildPreference::FastTrace;
    bool allow_update = false;
    bool allow_compaction = false;
};

enum class TriangleIndexFormat { None, UInt16, UInt32 };

struct TriangleGeometryDesc {
    uint32_t vertex_count;
    size_t vertex_stride;
    TriangleIndexFormat index_format;
    uint32_t triangle_count;
    bool is_opaque = true;
};

struct BoxGeometryDesc {
    uint32_t box_count;
    bool is_opaque = true;
};

struct TriangleMeshDesc {
    std::vector<TriangleGeometryDesc> geometries;
    AccelerationStructureBuildOptions options = {};
};

struct BoxSetDesc {
    std::vector<BoxGeometryDesc> geometries;
    AccelerationStructureBuildOptions options = {};
};

struct InstanceListDesc {
    uint32_t instance_count;
    AccelerationStructureBuildOptions options = {};
};

struct BoxBounds {
    std::array<float, 3> lower;
    std::array<float, 3> upper;
};

enum class AccelerationStructureInstanceFlags : uint8_t {
    None = 0,
    DisableCulling = 1,
    FlipFacing = 2,
    ForceOpaque = 4,
    ForceNonOpaque = 8,
};

struct AccelerationStructureInstance {
    std::array<std::array<float, 4>, 3> transform;
    uint32_t custom_index : 24;
    uint32_t mask : 8;
    uint32_t shader_binding_table_offset : 24;
    uint32_t flags : 8;
    uint64_t bottom_level;
};

enum class AccelerationStructureBuildMode { Build, Update };

enum class AccelerationStructureCopyMode { Clone, Compact };

class IAccelerationStructure {
  public:
    virtual ~IAccelerationStructure() = default;

    virtual uint64_t GetHandle() const = 0;
    virtual size_t GetMemorySize() const = 0;
    virtual size_t GetScratchSize(AccelerationStructureBuildMode mode) const = 0;
    virtual size_t GetCompactedSize() const = 0;

    size_t MeasureCopy(AccelerationStructureCopyMode mode) const;
    void RequireRoomForCopy(
        const IAccelerationStructure& source,
        AccelerationStructureCopyMode mode
    ) const;
};

struct BufferRange {
    const IBuffer& buffer;
    size_t offset;

    uint64_t GetDeviceAddress() const
    {
        return buffer.GetDeviceAddress() + offset;
    }
};

struct TriangleInput {
    BufferRange vertices;
    std::optional<BufferRange> indices;
};

struct TriangleBuild {
    IAccelerationStructure& target;
    std::vector<TriangleInput> geometries;
    BufferRange scratch;
    AccelerationStructureBuildMode mode = AccelerationStructureBuildMode::Build;
};

struct BoxBuild {
    IAccelerationStructure& target;
    std::vector<BufferRange> geometries;
    BufferRange scratch;
    AccelerationStructureBuildMode mode = AccelerationStructureBuildMode::Build;
};

struct InstanceBuild {
    IAccelerationStructure& target;
    BufferRange instances;
    BufferRange scratch;
    AccelerationStructureBuildMode mode = AccelerationStructureBuildMode::Build;
};

class IRayTracing {
  public:
    virtual ~IRayTracing() = default;

    virtual std::unique_ptr<IAccelerationStructure> CreateAccelerationStructure(
        const TriangleMeshDesc& desc
    ) = 0;
    virtual std::unique_ptr<IAccelerationStructure> CreateAccelerationStructure(
        const BoxSetDesc& desc
    ) = 0;
    virtual std::unique_ptr<IAccelerationStructure> CreateAccelerationStructure(
        const InstanceListDesc& desc
    ) = 0;
    virtual std::unique_ptr<IAccelerationStructure> CreateAccelerationStructureCopy(
        const IAccelerationStructure& source,
        AccelerationStructureCopyMode mode
    ) = 0;

    virtual void BuildAccelerationStructures(
        ICommandList& commands,
        const std::vector<TriangleBuild>& builds
    ) = 0;
    virtual void BuildAccelerationStructures(
        ICommandList& commands,
        const std::vector<BoxBuild>& builds
    ) = 0;
    virtual void BuildAccelerationStructures(
        ICommandList& commands,
        const std::vector<InstanceBuild>& builds
    ) = 0;
    virtual void WriteCompactedSize(
        ICommandList& commands,
        const IAccelerationStructure& structure
    ) = 0;
    virtual void CopyAccelerationStructure(
        ICommandList& commands,
        const IAccelerationStructure& source,
        IAccelerationStructure& target,
        AccelerationStructureCopyMode mode
    ) = 0;
};

}  // namespace chrono_compute
