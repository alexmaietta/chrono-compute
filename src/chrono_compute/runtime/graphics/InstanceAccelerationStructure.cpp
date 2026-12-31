// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/graphics/InstanceAccelerationStructure.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <map>
#include <mutex>
#include <set>
#include <utility>

#include "InstanceRecords_kernels.h"
#include "chrono_compute/runtime/backends/IRayTracing.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Allocation.h"
#include "chrono_compute/runtime/device/Buffer.h"
#include "chrono_compute/runtime/device/Capture.h"
#include "chrono_compute/runtime/device/GpuZone.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "chrono_compute/runtime/graphics/BuildDescriptions.h"
#include "chrono_compute/runtime/graphics/kernels/InstanceRecord.h"

namespace chrono_compute::graphics {

static_assert(
    sizeof(InstanceRecord) == sizeof(AccelerationStructureInstance),
    "Instance records match the backend's instance layout"
);
static_assert(
    static_cast<uint8_t>(InstanceFlags::DisableCulling) ==
            static_cast<uint8_t>(AccelerationStructureInstanceFlags::DisableCulling) &&
        static_cast<uint8_t>(InstanceFlags::FlipFacing) ==
            static_cast<uint8_t>(AccelerationStructureInstanceFlags::FlipFacing) &&
        static_cast<uint8_t>(InstanceFlags::ForceOpaque) ==
            static_cast<uint8_t>(AccelerationStructureInstanceFlags::ForceOpaque) &&
        static_cast<uint8_t>(InstanceFlags::ForceNonOpaque) ==
            static_cast<uint8_t>(AccelerationStructureInstanceFlags::ForceNonOpaque),
    "Instance flags match the backend's instance flags"
);

namespace {

using Shape = InstanceAccelerationStructure::Shape;

const Shape& RequireShape(const Shape& shape)
{
    const auto [structure_count, instance_count] = shape;
    if (structure_count < 0 || instance_count < 0)
        throw ArgumentError(
            "Instance structures need non-negative structure and instance counts, not {} and {}",
            structure_count,
            instance_count
        );
    return shape;
}

std::vector<uint64_t> ListIds(const std::vector<BottomLevelAccelerationStructure>& bottom_levels)
{
    std::vector<uint64_t> ids;
    for (const BottomLevelAccelerationStructure& bottom_level : bottom_levels)
        ids.push_back(bottom_level.GetId());
    return ids;
}

std::vector<std::shared_ptr<IAccelerationStructure>> CreateStructures(
    const Shape& shape,
    const AccelerationStructureOptions& options,
    const Device& device
)
{
    const auto [structure_count, instance_count] = shape;
    const InstanceListDesc instances = {
        static_cast<uint32_t>(instance_count), DescribeBuildOptions(options)
    };

    IRayTracing& ray_tracing = device.GetBackend().GetRayTracing();
    std::vector<std::shared_ptr<IAccelerationStructure>> structures;
    for (int32_t structure = 0; structure < structure_count; ++structure)
    {
        structures.push_back(AllocateMemory(device, [&] {
            std::unique_ptr<IAccelerationStructure> created =
                ray_tracing.CreateAccelerationStructure(instances);
            const size_t size = created->GetMemorySize();
            return device.AdoptResource(std::move(created), size);
        }));
    }
    return structures;
}

size_t MeasureScratchSlice(
    const std::vector<std::shared_ptr<IAccelerationStructure>>& structures,
    const AccelerationStructureOptions& options
)
{
    if (structures.empty())
        return 0;

    const IAccelerationStructure& structure = *structures.front();
    const size_t build_scratch = structure.GetScratchSize(AccelerationStructureBuildMode::Build);
    if (!options.allow_update)
        return build_scratch;
    return std::max(
        build_scratch, structure.GetScratchSize(AccelerationStructureBuildMode::Update)
    );
}

std::vector<uint64_t> ListHandles(
    const std::vector<std::shared_ptr<IAccelerationStructure>>& structures
)
{
    std::vector<uint64_t> handles;
    for (const std::shared_ptr<IAccelerationStructure>& structure : structures)
        handles.push_back(structure->GetHandle());
    return handles;
}

template <typename T>
void RequireInstanceShape(const Array<T, 2>& values, const Shape& shape, const char* name)
{
    const Shape given = values.GetShape();
    if (given == shape)
        return;

    const auto [structure_count, instance_count] = shape;
    throw ArgumentError(
        "{} structures of {} instances each need {} of that shape, not {} by {}",
        structure_count,
        instance_count,
        name,
        given[0],
        given[1]
    );
}

template <typename T>
Array<T, 2> Broadcast(const T& value, const Shape& shape, const Stream& stream)
{
    const Array<T> single = Full<T, 1>({1}, value, stream);
    return Array<T, 2>(AnyArray(single.GetBuffer(), dtype_for<T>, {shape[0], shape[1]}, {0, 0}));
}

}  // namespace

class InstanceState {
  public:
    InstanceState(
        std::vector<BottomLevelAccelerationStructure> bottom_levels,
        const Shape& shape,
        const AccelerationStructureOptions& options,
        const Stream& stream
    )
        : m_shape(RequireShape(shape)),
          m_options(options),
          m_bottom_level_ids(ListIds(bottom_levels), stream),
          m_records(Zeros<InstanceRecord, 2>(shape, stream)),
          m_zero_indices(Broadcast<int32_t>(0, shape, stream)),
          m_zero_flags(Broadcast<uint8_t>(0, shape, stream)),
          m_unit_scales(Broadcast<Vec3>({1.0f, 1.0f, 1.0f}, shape, stream)),
          m_structures(CreateStructures(shape, options, stream.GetDevice())),
          m_scratch_slice(MeasureScratchSlice(m_structures, options)),
          m_scratch(stream.GetDevice(), m_scratch_slice * m_structures.size()),
          m_ids(ListHandles(m_structures), stream),
          m_bottom_levels(std::move(bottom_levels))
    {
        CHRONO_COMPUTE_PROFILE_GPU_ZONE("Instance level build", stream);
        const Array<Transform, 2> poses =
            Broadcast<Transform>(TransformIdentity<float>(), shape, stream);
        const Array<uint8_t, 2>& hidden = m_zero_flags;
        WriteRecords({poses, m_zero_indices, hidden}, stream);
        RecordBuilds(AccelerationStructureBuildMode::Build, stream);
    }

    Shape GetShape() const
    {
        return m_shape;
    }

    uint64_t GetId(int32_t structure) const
    {
        RequireStructure(structure);
        return m_structures[static_cast<size_t>(structure)]->GetHandle();
    }

    Array<uint64_t> GetIds() const
    {
        return m_ids;
    }

    size_t GetMemorySize() const
    {
        size_t memory_size = 0;
        for (const std::shared_ptr<IAccelerationStructure>& structure : m_structures)
            memory_size += structure->GetMemorySize();
        return memory_size;
    }

    void ReplaceBottomLevel(
        int32_t index,
        BottomLevelAccelerationStructure bottom_level,
        const Stream& stream
    )
    {
        if (stream.IsCapturing())
            throw UnsupportedError("Replacing a bottom level cannot be captured");

        const int32_t bottom_level_count = static_cast<int32_t>(m_bottom_levels.size());
        const bool is_inside = index >= 0 && index < bottom_level_count;
        if (!is_inside)
            throw ArgumentError(
                "There are {} bottom levels and none at index {}", bottom_level_count, index
            );
        RequireSameDevice(stream.GetDevice(), bottom_level.GetDevice());

        m_bottom_levels[static_cast<size_t>(index)] = std::move(bottom_level);
        m_bottom_level_ids.Assign(ListIds(m_bottom_levels), stream);
    }

    void Rebuild(const InstanceInputs& inputs, const Stream& stream) const
    {
        CHRONO_COMPUTE_PROFILE_GPU_ZONE("Instance level rebuild", stream);
        WriteRecords(inputs, stream);
        Build(AccelerationStructureBuildMode::Build, stream);
    }

    void RebuildStructures(
        const InstanceInputs& inputs,
        const std::vector<int32_t>& structures,
        const Stream& stream
    ) const
    {
        const std::set<int32_t> listed = RequireStructures(structures);
        if (listed.empty())
            return;

        CHRONO_COMPUTE_PROFILE_GPU_ZONE("Instance level rebuild", stream);
        WriteRecords(inputs, stream);
        BuildListed(listed, AccelerationStructureBuildMode::Build, stream);
    }

    void Refit(const InstanceInputs& inputs, const Stream& stream) const
    {
        RequireUpdatable(m_options);

        CHRONO_COMPUTE_PROFILE_GPU_ZONE("Instance level refit", stream);
        WriteRecords(inputs, stream);
        Build(AccelerationStructureBuildMode::Update, stream);
    }

    void RefitStructures(
        const InstanceInputs& inputs,
        const std::vector<int32_t>& structures,
        const Stream& stream
    ) const
    {
        RequireUpdatable(m_options);
        const std::set<int32_t> listed = RequireStructures(structures);
        if (listed.empty())
            return;

        CHRONO_COMPUTE_PROFILE_GPU_ZONE("Instance level refit", stream);
        WriteRecords(inputs, stream);
        BuildListed(listed, AccelerationStructureBuildMode::Update, stream);
    }

    void Refit(
        const Array<Transform, 2>& poses,
        const Array<Vec3, 2>& scales,
        const Stream& stream
    ) const
    {
        RequireUpdatable(m_options);
        RequireInstanceShape(poses, m_shape, "poses");
        RequireInstanceShape(scales, m_shape, "scales");

        CHRONO_COMPUTE_PROFILE_GPU_ZONE("Instance level refit", stream);
        Launch(WriteInstancePlacements, DescribeGrid(), {poses, scales, m_records}, stream);
        Build(AccelerationStructureBuildMode::Update, stream);
    }

    const Array<Vec3, 2>& GetUnitScales() const
    {
        return m_unit_scales;
    }

  private:
    void RequireStructure(int32_t structure) const
    {
        const int32_t structure_count = m_shape[0];
        const bool is_inside = structure >= 0 && structure < structure_count;
        if (!is_inside)
            throw ArgumentError(
                "There are {} structures and none at index {}", structure_count, structure
            );
    }

    std::set<int32_t> RequireStructures(const std::vector<int32_t>& structures) const
    {
        for (const int32_t structure : structures)
            RequireStructure(structure);
        return {structures.begin(), structures.end()};
    }

    void WriteRecords(const InstanceInputs& inputs, const Stream& stream) const
    {
        const Array<int32_t, 2> custom_indices = inputs.custom_indices.value_or(m_zero_indices);
        const Array<uint8_t, 2> flags = inputs.flags.value_or(m_zero_flags);
        const Array<Vec3, 2> scales = inputs.scales.value_or(m_unit_scales);

        RequireInstanceShape(inputs.poses, m_shape, "poses");
        RequireInstanceShape(inputs.bottom_levels, m_shape, "bottom levels");
        RequireInstanceShape(inputs.masks, m_shape, "masks");
        RequireInstanceShape(custom_indices, m_shape, "custom indices");
        RequireInstanceShape(flags, m_shape, "flags");
        RequireInstanceShape(scales, m_shape, "scales");

        Launch(
            WriteInstanceRecords,
            DescribeGrid(),
            {inputs.poses,
             scales,
             inputs.bottom_levels,
             inputs.masks,
             custom_indices,
             flags,
             m_bottom_level_ids,
             m_records},
            stream
        );
    }

    std::array<uint32_t, 3> DescribeGrid() const
    {
        const auto [structure_count, instance_count] = m_shape;
        return {static_cast<uint32_t>(instance_count), static_cast<uint32_t>(structure_count), 1};
    }

    void Build(AccelerationStructureBuildMode mode, const Stream& stream) const
    {
        if (stream.IsCapturing())
        {
            RecordBuilds(mode, stream);
            return;
        }

        const ScopedReplayPolicy allowed(std::nullopt);
        CaptureLaunch(FindBuildGraph(mode, stream.GetQueueKind()), stream);
    }

    void BuildListed(
        const std::set<int32_t>& structures,
        AccelerationStructureBuildMode mode,
        const Stream& stream
    ) const
    {
        constexpr size_t cheapest_replayed_share = 4;
        const bool lists_many = cheapest_replayed_share * structures.size() >= m_structures.size();
        const bool is_replay_cheaper = lists_many && !stream.IsCapturing();
        if (is_replay_cheaper)
        {
            Build(mode, stream);
            return;
        }

        std::vector<InstanceBuild> builds;
        for (const int32_t structure : structures)
            builds.push_back(DescribeBuild(static_cast<size_t>(structure), mode));
        RecordBuilds(builds, stream);
    }

    Graph FindBuildGraph(AccelerationStructureBuildMode mode, QueueKind queue_kind) const
    {
        const std::lock_guard<std::mutex> lock(m_build_graphs_mutex);
        const std::pair key(mode, queue_kind);
        const auto found = m_build_graphs.find(key);
        if (found != m_build_graphs.end())
            return found->second;

        const Stream recorder(m_scratch.GetDevice(), {queue_kind});
        ScopedCapture capture(recorder);
        RecordBuilds(mode, recorder);
        return m_build_graphs.emplace(key, capture.End()).first->second;
    }

    void RecordBuilds(AccelerationStructureBuildMode mode, const Stream& stream) const
    {
        std::vector<InstanceBuild> builds;
        for (size_t structure = 0; structure < m_structures.size(); ++structure)
            builds.push_back(DescribeBuild(structure, mode));
        RecordBuilds(builds, stream);
    }

    void RecordBuilds(const std::vector<InstanceBuild>& builds, const Stream& stream) const
    {
        IRayTracing& ray_tracing = stream.GetDevice().GetBackend().GetRayTracing();
        ray_tracing.BuildAccelerationStructures(*stream.GetCommandList(), builds);
    }

    InstanceBuild DescribeBuild(size_t structure, AccelerationStructureBuildMode mode) const
    {
        const size_t instance_count = static_cast<size_t>(m_shape[1]);
        const size_t bytes_per_structure = instance_count * sizeof(InstanceRecord);
        return {
            *m_structures[structure],
            {m_records.GetBuffer().GetBackend(), structure * bytes_per_structure},
            {m_scratch.GetBackend(), structure * m_scratch_slice},
            mode
        };
    }

    Shape m_shape;
    AccelerationStructureOptions m_options;
    Array<uint64_t> m_bottom_level_ids;
    Array<InstanceRecord, 2> m_records;
    Array<int32_t, 2> m_zero_indices;
    Array<uint8_t, 2> m_zero_flags;
    Array<Vec3, 2> m_unit_scales;
    std::vector<std::shared_ptr<IAccelerationStructure>> m_structures;
    size_t m_scratch_slice;
    Buffer m_scratch;
    Array<uint64_t> m_ids;
    std::vector<BottomLevelAccelerationStructure> m_bottom_levels;
    mutable std::mutex m_build_graphs_mutex;
    mutable std::map<std::pair<AccelerationStructureBuildMode, QueueKind>, Graph> m_build_graphs;
};

InstanceAccelerationStructure::InstanceAccelerationStructure(
    std::vector<BottomLevelAccelerationStructure> bottom_levels,
    const Shape& shape,
    const AccelerationStructureOptions& options,
    const Stream& stream
)
    : m_state([&] {
          const ScopedMemoryLabel label(acceleration_structure_memory_label);
          return std::make_shared<InstanceState>(std::move(bottom_levels), shape, options, stream);
      }())
{
}

InstanceAccelerationStructure::Shape InstanceAccelerationStructure::GetShape() const
{
    return m_state->GetShape();
}

uint64_t InstanceAccelerationStructure::GetId(int32_t structure) const
{
    return m_state->GetId(structure);
}

Array<uint64_t> InstanceAccelerationStructure::GetIds() const
{
    return m_state->GetIds();
}

size_t InstanceAccelerationStructure::GetMemorySize() const
{
    return m_state->GetMemorySize();
}

void InstanceAccelerationStructure::ReplaceBottomLevel(
    int32_t index,
    BottomLevelAccelerationStructure bottom_level,
    const Stream& stream
)
{
    m_state->ReplaceBottomLevel(index, std::move(bottom_level), stream);
}

void InstanceAccelerationStructure::Rebuild(
    const InstanceInputs& inputs,
    const Stream& stream
) const
{
    m_state->Rebuild(inputs, stream);
}

void InstanceAccelerationStructure::RebuildStructures(
    const InstanceInputs& inputs,
    const std::vector<int32_t>& structures,
    const Stream& stream
) const
{
    m_state->RebuildStructures(inputs, structures, stream);
}

void InstanceAccelerationStructure::Refit(const InstanceInputs& inputs, const Stream& stream) const
{
    m_state->Refit(inputs, stream);
}

void InstanceAccelerationStructure::RefitStructures(
    const InstanceInputs& inputs,
    const std::vector<int32_t>& structures,
    const Stream& stream
) const
{
    m_state->RefitStructures(inputs, structures, stream);
}

void InstanceAccelerationStructure::Refit(
    const Array<Transform, 2>& poses,
    const Stream& stream
) const
{
    m_state->Refit(poses, m_state->GetUnitScales(), stream);
}

void InstanceAccelerationStructure::Refit(
    const Array<Transform, 2>& poses,
    const Array<Vec3, 2>& scales,
    const Stream& stream
) const
{
    m_state->Refit(poses, scales, stream);
}

}  // namespace chrono_compute::graphics
