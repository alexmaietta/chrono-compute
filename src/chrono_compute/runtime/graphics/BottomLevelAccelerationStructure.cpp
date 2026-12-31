// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/graphics/BottomLevelAccelerationStructure.h"

#include <cstddef>
#include <optional>
#include <unordered_set>
#include <utility>
#include <variant>

#include "Boxes_kernels.h"
#include "chrono_compute/runtime/backends/IRayTracing.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Allocation.h"
#include "chrono_compute/runtime/device/Buffer.h"
#include "chrono_compute/runtime/device/GpuZone.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "chrono_compute/runtime/graphics/BuildDescriptions.h"

namespace chrono_compute::graphics {

namespace {

std::shared_ptr<IAccelerationStructure> CreateStructure(
    const StructureDesc& desc,
    const Device& device
)
{
    IRayTracing& ray_tracing = device.GetBackend().GetRayTracing();
    return std::visit(
        [&](const auto& kind) {
            return AllocateMemory(device, [&] {
                std::unique_ptr<IAccelerationStructure> structure =
                    ray_tracing.CreateAccelerationStructure(kind);
                const size_t size = structure->GetMemorySize();
                return device.AdoptResource(std::move(structure), size);
            });
        },
        desc
    );
}

std::optional<Buffer> CreateUpdateScratch(
    const IAccelerationStructure& structure,
    const AccelerationStructureOptions& options,
    const Device& device
)
{
    if (!options.allow_update)
        return std::nullopt;
    return Buffer(device, structure.GetScratchSize(AccelerationStructureBuildMode::Update));
}

std::vector<Array<Vec3, 2>> CreateBoxBuffers(const StructureDesc& desc, const Device& device)
{
    std::vector<Array<Vec3, 2>> boxes;
    if (const BoxSetDesc* box_set = std::get_if<BoxSetDesc>(&desc))
    {
        for (const BoxGeometryDesc& geometry : box_set->geometries)
            boxes.push_back(Empty<Vec3, 2>({static_cast<int32_t>(geometry.box_count), 2}, device));
    }
    return boxes;
}

void RequireDistinct(const std::vector<BottomLevelAccelerationStructure>& bottom_levels)
{
    std::unordered_set<uint64_t> ids;
    for (const BottomLevelAccelerationStructure& bottom_level : bottom_levels)
    {
        const bool is_repeated = !ids.insert(bottom_level.GetId()).second;
        if (is_repeated)
            throw ArgumentError("A batch lists the same bottom level twice");
    }
}

}  // namespace

class BottomLevelState {
  public:
    BottomLevelState(
        const StructureDesc& desc,
        const BottomLevelOptions& options,
        const Device& device
    )
        : BottomLevelState(desc, options.build, CreateStructure(desc, device), device)
    {
    }

    BottomLevelState(
        StructureDesc desc,
        const AccelerationStructureOptions& build_options,
        std::shared_ptr<IAccelerationStructure> structure,
        const Device& device
    )
        : m_device(device),
          m_desc(std::move(desc)),
          m_build_options(build_options),
          m_structure(std::move(structure)),
          m_update_scratch(CreateUpdateScratch(*m_structure, build_options, device)),
          m_boxes(CreateBoxBuffers(m_desc, device))
    {
    }

    const Device& GetDevice() const
    {
        return m_device;
    }

    uint64_t GetId() const
    {
        return m_structure->GetHandle();
    }

    size_t GetMemorySize() const
    {
        return m_structure->GetMemorySize();
    }

    IAccelerationStructure& GetStructure() const
    {
        return *m_structure;
    }

    size_t GetBuildScratchSize() const
    {
        return m_structure->GetScratchSize(AccelerationStructureBuildMode::Build);
    }

    template <typename Geometry>
    void RequireBuiltShape(const std::vector<Geometry>& geometries) const
    {
        RequireSameShape(m_desc, DescribeStructure(geometries, {}));
    }

    void RequireRebuildable() const
    {
        if (m_is_compacted)
            throw ArgumentError("A compacted bottom level can be refitted but not rebuilt");
    }

    BufferRange LocateUpdateScratch() const
    {
        RequireUpdatable(m_build_options);
        return {m_update_scratch->GetBackend(), 0};
    }

    std::vector<BufferRange> LocateBoxes() const
    {
        std::vector<BufferRange> inputs;
        for (const Array<Vec3, 2>& boxes : m_boxes)
            inputs.push_back(LocateArray(boxes));
        return inputs;
    }

    void WriteBoxes(const std::vector<BoxGeometry>& geometries, const Stream& stream) const
    {
        for (size_t index = 0; index < geometries.size(); ++index)
        {
            const Array<Vec3, 2>& boxes = m_boxes[index];
            const BoxGeometry& geometry = geometries[index];
            Launch(
                PackBoxes, boxes.GetShape()[0], {geometry.lowers, geometry.uppers, boxes}, stream
            );
        }
    }

    void WriteCompactedSize(const Stream& stream) const
    {
        IRayTracing& ray_tracing = stream.GetDevice().GetBackend().GetRayTracing();
        ray_tracing.WriteCompactedSize(*stream.GetCommandList(), *m_structure);
    }

    void Compact(const Stream& stream)
    {
        m_structure = RecordCopy(AccelerationStructureCopyMode::Compact, stream);
        m_is_compacted = true;
    }

    std::shared_ptr<const BottomLevelState> Clone(const Stream& stream) const
    {
        RequireSameDevice(stream.GetDevice(), m_device);

        std::shared_ptr<BottomLevelState> clone = std::make_shared<BottomLevelState>(
            m_desc,
            m_build_options,
            RecordCopy(AccelerationStructureCopyMode::Clone, stream),
            stream.GetDevice()
        );
        clone->m_is_compacted = m_is_compacted;
        return clone;
    }

  private:
    std::shared_ptr<IAccelerationStructure> RecordCopy(
        AccelerationStructureCopyMode mode,
        const Stream& stream
    ) const
    {
        const ScopedMemoryLabel label(acceleration_structure_memory_label);
        IRayTracing& ray_tracing = stream.GetDevice().GetBackend().GetRayTracing();
        const std::shared_ptr<IAccelerationStructure> copy =
            AllocateMemory(stream.GetDevice(), [&] {
                std::unique_ptr<IAccelerationStructure> created =
                    ray_tracing.CreateAccelerationStructureCopy(*m_structure, mode);
                const size_t size = created->GetMemorySize();
                return stream.GetDevice().AdoptResource(std::move(created), size);
            });
        ray_tracing.CopyAccelerationStructure(*stream.GetCommandList(), *m_structure, *copy, mode);
        return copy;
    }

    Device m_device;
    StructureDesc m_desc;
    AccelerationStructureOptions m_build_options;
    std::shared_ptr<IAccelerationStructure> m_structure;
    std::optional<Buffer> m_update_scratch;
    std::vector<Array<Vec3, 2>> m_boxes;
    bool m_is_compacted = false;
};

namespace {

using States = std::vector<std::shared_ptr<const BottomLevelState>>;

void RecordBuilds(
    const States& states,
    const std::vector<std::vector<TriangleGeometry>>& geometry_lists,
    const std::vector<BufferRange>& scratches,
    AccelerationStructureBuildMode mode,
    const Stream& stream
)
{
    std::vector<TriangleBuild> builds;
    for (size_t index = 0; index < states.size(); ++index)
        builds.push_back(
            {states[index]->GetStructure(),
             LocateTriangles(geometry_lists[index], stream.GetDevice()),
             scratches[index],
             mode}
        );

    IRayTracing& ray_tracing = stream.GetDevice().GetBackend().GetRayTracing();
    ray_tracing.BuildAccelerationStructures(*stream.GetCommandList(), builds);
}

void RecordBuilds(
    const States& states,
    const std::vector<std::vector<BoxGeometry>>& geometry_lists,
    const std::vector<BufferRange>& scratches,
    AccelerationStructureBuildMode mode,
    const Stream& stream
)
{
    std::vector<BoxBuild> builds;
    for (size_t index = 0; index < states.size(); ++index)
    {
        states[index]->WriteBoxes(geometry_lists[index], stream);
        builds.push_back(
            {states[index]->GetStructure(), states[index]->LocateBoxes(), scratches[index], mode}
        );
    }

    IRayTracing& ray_tracing = stream.GetDevice().GetBackend().GetRayTracing();
    ray_tracing.BuildAccelerationStructures(*stream.GetCommandList(), builds);
}

std::vector<size_t> ScanBuildScratchOffsets(const States& states)
{
    std::vector<size_t> offsets = {0};
    for (const std::shared_ptr<const BottomLevelState>& state : states)
        offsets.push_back(offsets.back() + state->GetBuildScratchSize());
    return offsets;
}

template <typename Geometry>
void RecordFullBuilds(
    const States& states,
    const std::vector<std::vector<Geometry>>& geometry_lists,
    const Stream& stream
)
{
    const std::vector<size_t> offsets = ScanBuildScratchOffsets(states);
    const Buffer scratch(stream.GetDevice(), offsets.back());

    std::vector<BufferRange> scratches;
    for (size_t index = 0; index < states.size(); ++index)
        scratches.push_back({scratch.GetBackend(), offsets[index]});
    RecordBuilds(states, geometry_lists, scratches, AccelerationStructureBuildMode::Build, stream);
}

void CompactAll(const std::vector<std::shared_ptr<BottomLevelState>>& states, const Stream& stream)
{
    CHRONO_COMPUTE_PROFILE_GPU_ZONE("Bottom level compaction", stream);
    for (const std::shared_ptr<BottomLevelState>& state : states)
        state->WriteCompactedSize(stream);
    stream.Synchronize();

    for (const std::shared_ptr<BottomLevelState>& state : states)
        state->Compact(stream);
}

}  // namespace

class BottomLevelBatch {
  public:
    template <typename Geometry>
    static std::vector<BottomLevelAccelerationStructure> Build(
        const std::vector<std::vector<Geometry>>& geometry_lists,
        const BottomLevelOptions& options,
        const Stream& stream
    )
    {
        if (options.compact && stream.IsCapturing())
            throw UnsupportedError("Compacting bottom levels cannot be captured");

        const ScopedMemoryLabel label(acceleration_structure_memory_label);
        CHRONO_COMPUTE_PROFILE_GPU_ZONE("Bottom level build", stream);
        std::vector<std::shared_ptr<BottomLevelState>> states;
        for (const std::vector<Geometry>& geometries : geometry_lists)
            states.push_back(
                std::make_shared<BottomLevelState>(
                    DescribeStructure(geometries, options), options, stream.GetDevice()
                )
            );

        RecordFullBuilds(States(states.begin(), states.end()), geometry_lists, stream);
        if (options.compact)
            CompactAll(states, stream);

        std::vector<BottomLevelAccelerationStructure> bottom_levels;
        for (const std::shared_ptr<BottomLevelState>& state : states)
            bottom_levels.push_back(BottomLevelAccelerationStructure(state));
        return bottom_levels;
    }

    template <typename Geometry>
    static void Rebuild(
        const std::vector<BottomLevelAccelerationStructure>& bottom_levels,
        const std::vector<std::vector<Geometry>>& geometry_lists,
        const Stream& stream
    )
    {
        const States states = ListStates(bottom_levels, geometry_lists, stream);
        for (const std::shared_ptr<const BottomLevelState>& state : states)
            state->RequireRebuildable();

        const ScopedMemoryLabel label(acceleration_structure_memory_label);
        CHRONO_COMPUTE_PROFILE_GPU_ZONE("Bottom level rebuild", stream);
        RecordFullBuilds(states, geometry_lists, stream);
    }

    template <typename Geometry>
    static void Refit(
        const std::vector<BottomLevelAccelerationStructure>& bottom_levels,
        const std::vector<std::vector<Geometry>>& geometry_lists,
        const Stream& stream
    )
    {
        const States states = ListStates(bottom_levels, geometry_lists, stream);

        CHRONO_COMPUTE_PROFILE_GPU_ZONE("Bottom level refit", stream);
        std::vector<BufferRange> scratches;
        for (const std::shared_ptr<const BottomLevelState>& state : states)
            scratches.push_back(state->LocateUpdateScratch());
        RecordBuilds(
            states, geometry_lists, scratches, AccelerationStructureBuildMode::Update, stream
        );
    }

  private:
    template <typename Geometry>
    static States ListStates(
        const std::vector<BottomLevelAccelerationStructure>& bottom_levels,
        const std::vector<std::vector<Geometry>>& geometry_lists,
        const Stream& stream
    )
    {
        if (bottom_levels.size() != geometry_lists.size())
            throw ArgumentError(
                "A batch of {} bottom levels needs as many geometry lists, not {}",
                bottom_levels.size(),
                geometry_lists.size()
            );
        RequireDistinct(bottom_levels);

        States states;
        for (size_t index = 0; index < bottom_levels.size(); ++index)
        {
            const std::shared_ptr<const BottomLevelState>& state = bottom_levels[index].m_state;
            RequireSameDevice(stream.GetDevice(), state->GetDevice());
            state->RequireBuiltShape(geometry_lists[index]);
            states.push_back(state);
        }
        return states;
    }
};

BottomLevelAccelerationStructure::BottomLevelAccelerationStructure(
    const std::vector<TriangleGeometry>& geometries,
    const BottomLevelOptions& options,
    const Stream& stream
)
    : BottomLevelAccelerationStructure(BuildBottomLevels({geometries}, options, stream).front())
{
}

BottomLevelAccelerationStructure::BottomLevelAccelerationStructure(
    const std::vector<BoxGeometry>& geometries,
    const BottomLevelOptions& options,
    const Stream& stream
)
    : BottomLevelAccelerationStructure(BuildBottomLevels({geometries}, options, stream).front())
{
}

BottomLevelAccelerationStructure::BottomLevelAccelerationStructure(
    std::shared_ptr<const BottomLevelState> state
)
    : m_state(std::move(state))
{
}

const Device& BottomLevelAccelerationStructure::GetDevice() const
{
    return m_state->GetDevice();
}

uint64_t BottomLevelAccelerationStructure::GetId() const
{
    return m_state->GetId();
}

size_t BottomLevelAccelerationStructure::GetMemorySize() const
{
    return m_state->GetMemorySize();
}

BottomLevelAccelerationStructure BottomLevelAccelerationStructure::Clone(const Stream& stream) const
{
    return BottomLevelAccelerationStructure(m_state->Clone(stream));
}

void BottomLevelAccelerationStructure::Rebuild(
    const std::vector<TriangleGeometry>& geometries,
    const Stream& stream
) const
{
    RebuildBottomLevels({*this}, {geometries}, stream);
}

void BottomLevelAccelerationStructure::Rebuild(
    const std::vector<BoxGeometry>& geometries,
    const Stream& stream
) const
{
    RebuildBottomLevels({*this}, {geometries}, stream);
}

void BottomLevelAccelerationStructure::Refit(
    const std::vector<TriangleGeometry>& geometries,
    const Stream& stream
) const
{
    RefitBottomLevels({*this}, {geometries}, stream);
}

void BottomLevelAccelerationStructure::Refit(
    const std::vector<BoxGeometry>& geometries,
    const Stream& stream
) const
{
    RefitBottomLevels({*this}, {geometries}, stream);
}

std::vector<BottomLevelAccelerationStructure> BuildBottomLevels(
    const std::vector<std::vector<TriangleGeometry>>& geometry_lists,
    const BottomLevelOptions& options,
    const Stream& stream
)
{
    return BottomLevelBatch::Build(geometry_lists, options, stream);
}

std::vector<BottomLevelAccelerationStructure> BuildBottomLevels(
    const std::vector<std::vector<BoxGeometry>>& geometry_lists,
    const BottomLevelOptions& options,
    const Stream& stream
)
{
    return BottomLevelBatch::Build(geometry_lists, options, stream);
}

void RebuildBottomLevels(
    const std::vector<BottomLevelAccelerationStructure>& bottom_levels,
    const std::vector<std::vector<TriangleGeometry>>& geometry_lists,
    const Stream& stream
)
{
    BottomLevelBatch::Rebuild(bottom_levels, geometry_lists, stream);
}

void RebuildBottomLevels(
    const std::vector<BottomLevelAccelerationStructure>& bottom_levels,
    const std::vector<std::vector<BoxGeometry>>& geometry_lists,
    const Stream& stream
)
{
    BottomLevelBatch::Rebuild(bottom_levels, geometry_lists, stream);
}

void RefitBottomLevels(
    const std::vector<BottomLevelAccelerationStructure>& bottom_levels,
    const std::vector<std::vector<TriangleGeometry>>& geometry_lists,
    const Stream& stream
)
{
    BottomLevelBatch::Refit(bottom_levels, geometry_lists, stream);
}

void RefitBottomLevels(
    const std::vector<BottomLevelAccelerationStructure>& bottom_levels,
    const std::vector<std::vector<BoxGeometry>>& geometry_lists,
    const Stream& stream
)
{
    BottomLevelBatch::Refit(bottom_levels, geometry_lists, stream);
}

}  // namespace chrono_compute::graphics
