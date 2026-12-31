// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/AccelerationStructureShape.h"

#include <type_traits>
#include <utility>

#include "chrono_compute/runtime/core/Error.h"

namespace chrono_compute {

namespace {

constexpr size_t vertex_size = 3 * sizeof(float);
constexpr size_t vertex_alignment = sizeof(float);
constexpr size_t corner_count = 3;

void RequireInput(const BufferRange& input, size_t size, size_t alignment, const char* name)
{
    if (input.offset % alignment != 0)
        throw ArgumentError(
            "{} must start on a multiple of {} bytes, not at byte {}", name, alignment, input.offset
        );

    const size_t available =
        input.offset <= input.buffer.GetSize() ? input.buffer.GetSize() - input.offset : 0;
    if (available < size)
        throw ArgumentError(
            "Building an acceleration structure needs {} bytes of {} but the buffer has {}",
            size,
            name,
            available
        );
}

void RequireValidGeometry(const TriangleGeometryDesc& desc)
{
    if (desc.vertex_count == 0)
        throw ArgumentError("A triangle acceleration structure needs at least one vertex");

    const bool has_valid_stride =
        desc.vertex_stride >= vertex_size && desc.vertex_stride % vertex_alignment == 0;
    if (!has_valid_stride)
        throw ArgumentError(
            "Vertices need a stride of at least {} bytes in multiples of {}, not {}",
            vertex_size,
            vertex_alignment,
            desc.vertex_stride
        );

    const bool is_unindexed = desc.index_format == TriangleIndexFormat::None;
    const bool has_enough_vertices = desc.vertex_count >= corner_count * desc.triangle_count;
    if (is_unindexed && !has_enough_vertices)
        throw ArgumentError(
            "{} unindexed triangles need {} vertices, not {}",
            desc.triangle_count,
            corner_count * desc.triangle_count,
            desc.vertex_count
        );
}

size_t MeasureIndex(TriangleIndexFormat format)
{
    switch (format)
    {
    case TriangleIndexFormat::None:
        return 0;
    case TriangleIndexFormat::UInt16:
        return sizeof(uint16_t);
    case TriangleIndexFormat::UInt32:
        return sizeof(uint32_t);
    }
    throw ArgumentError("Unknown triangle index format {}", static_cast<int>(format));
}

void RequireValidGeometry(const BoxGeometryDesc&) {}

void RequireValidContents(const InstanceCount&) {}

template <typename Geometry>
void RequireValidContents(const std::vector<Geometry>& geometries)
{
    if (geometries.empty())
        throw ArgumentError("A bottom level acceleration structure needs at least one geometry");
    for (const Geometry& geometry : geometries)
        RequireValidGeometry(geometry);
}

}  // namespace

AccelerationStructureShape::AccelerationStructureShape(
    Contents contents,
    const AccelerationStructureBuildOptions& options
)
    : m_contents(std::move(contents)),
      m_options(options)
{
    std::visit([](const auto& valid) { RequireValidContents(valid); }, m_contents);
}

const AccelerationStructureShape::Contents& AccelerationStructureShape::GetContents() const
{
    return m_contents;
}

const AccelerationStructureBuildOptions& AccelerationStructureShape::GetOptions() const
{
    return m_options;
}

template <typename Geometry>
const std::vector<Geometry>& AccelerationStructureShape::RequireGeometries(size_t input_count) const
{
    constexpr bool holds_triangles = std::is_same_v<Geometry, TriangleGeometryDesc>;

    if (std::holds_alternative<InstanceCount>(m_contents))
        throw ArgumentError("Building an acceleration structure from inputs of the other level");

    const auto* geometries = std::get_if<std::vector<Geometry>>(&m_contents);
    if (!geometries)
        throw ArgumentError(
            holds_triangles ? "Building a box acceleration structure from triangles"
                            : "Building a triangle acceleration structure from boxes"
        );
    if (geometries->size() != input_count)
        throw ArgumentError(
            "An acceleration structure of {} geometries was built from {}",
            geometries->size(),
            input_count
        );
    return *geometries;
}

const std::vector<TriangleGeometryDesc>& AccelerationStructureShape::RequireMatchingInputs(
    const std::vector<TriangleInput>& inputs
) const
{
    const auto& geometries = RequireGeometries<TriangleGeometryDesc>(inputs.size());

    for (size_t index = 0; index < inputs.size(); ++index)
    {
        const TriangleGeometryDesc& geometry = geometries[index];
        const TriangleInput& input = inputs[index];
        const size_t vertex_bytes =
            size_t{geometry.vertex_count - 1} * geometry.vertex_stride + vertex_size;
        RequireInput(input.vertices, vertex_bytes, vertex_alignment, "vertices");

        const bool is_indexed = geometry.index_format != TriangleIndexFormat::None;
        if (is_indexed != input.indices.has_value())
            throw ArgumentError(
                "Geometry {} was created {} indices and must be built the same way",
                index,
                is_indexed ? "with" : "without"
            );
        if (!is_indexed)
            continue;

        const size_t index_size = MeasureIndex(geometry.index_format);
        const size_t index_bytes = geometry.triangle_count * corner_count * index_size;
        RequireInput(*input.indices, index_bytes, index_size, "indices");
    }
    return geometries;
}

const std::vector<BoxGeometryDesc>& AccelerationStructureShape::RequireMatchingInputs(
    const std::vector<BufferRange>& boxes
) const
{
    constexpr size_t box_alignment = 8;
    const auto& geometries = RequireGeometries<BoxGeometryDesc>(boxes.size());

    for (size_t index = 0; index < boxes.size(); ++index)
    {
        const size_t box_bytes = geometries[index].box_count * sizeof(BoxBounds);
        RequireInput(boxes[index], box_bytes, box_alignment, "boxes");
    }
    return geometries;
}

InstanceCount AccelerationStructureShape::RequireMatchingInputs(const BufferRange& instances) const
{
    constexpr size_t instance_alignment = 16;

    const auto* count = std::get_if<InstanceCount>(&m_contents);
    if (!count)
        throw ArgumentError("Building an acceleration structure from inputs of the other level");

    const size_t instance_bytes = count->value * sizeof(AccelerationStructureInstance);
    RequireInput(instances, instance_bytes, instance_alignment, "instances");
    return *count;
}

void AccelerationStructureShape::RequireBuildable(
    const IAccelerationStructure& target,
    size_t built_size,
    const BufferRange& scratch,
    AccelerationStructureBuildMode mode
) const
{
    const bool is_update = mode == AccelerationStructureBuildMode::Update;
    if (is_update && !m_options.allow_update)
        throw ArgumentError("Updating an acceleration structure built without allow_update");

    const bool has_room_to_build = target.GetMemorySize() >= built_size;
    if (!is_update && !has_room_to_build)
        throw ArgumentError(
            "A compacted acceleration structure can be updated but not built again"
        );

    RequireInput(scratch, target.GetScratchSize(mode), 1, "scratch");
}

}  // namespace chrono_compute
