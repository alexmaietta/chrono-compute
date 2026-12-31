// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/graphics/BuildDescriptions.h"

#include <algorithm>
#include <cstddef>
#include <optional>
#include <type_traits>

#include "chrono_compute/runtime/core/Error.h"

namespace chrono_compute::graphics {

namespace {

constexpr size_t corner_count = 3;

TriangleIndexFormat FindIndexFormat(const std::optional<AnyArray>& indices)
{
    if (!indices)
        return TriangleIndexFormat::None;

    const DataType& dtype = indices->GetDtype();
    if (dtype == dtype_for<uint16_t>)
        return TriangleIndexFormat::UInt16;
    if (dtype == dtype_for<int32_t> || dtype == dtype_for<uint32_t>)
        return TriangleIndexFormat::UInt32;
    throw ArgumentError("Triangle indices are int32, uint32 or uint16, not {}", dtype.GetName());
}

void RequireIndices(const AnyArray& indices)
{
    const bool is_index_list = indices.GetShape().size() == 1 && indices.IsContiguous();
    if (!is_index_list)
        throw ArgumentError("Triangle indices need a contiguous one-dimensional array");
}

TriangleGeometryDesc DescribeTriangles(const TriangleGeometry& geometry)
{
    const Array<Vec3>& points = geometry.points;
    if (points.GetSize() == 0)
        throw ArgumentError("An acceleration structure needs points for its triangles");

    const int32_t stride = points.GetStrides()[0];
    if (stride <= 0)
        throw ArgumentError("Triangle points need a positive stride, not {}", stride);

    if (geometry.indices)
        RequireIndices(*geometry.indices);

    const size_t corners = geometry.indices ? geometry.indices->GetSize() : points.GetSize();
    const bool has_whole_triangles = corners > 0 && corners % corner_count == 0;
    if (!has_whole_triangles)
        throw ArgumentError(
            "An acceleration structure needs three corners per triangle, not {}", corners
        );

    return {
        static_cast<uint32_t>(points.GetSize()),
        static_cast<size_t>(stride),
        FindIndexFormat(geometry.indices),
        static_cast<uint32_t>(corners / corner_count),
        geometry.is_opaque
    };
}

BoxGeometryDesc DescribeBoxes(const BoxGeometry& geometry)
{
    const size_t box_count = geometry.lowers.GetSize();
    if (box_count == 0 || geometry.uppers.GetSize() != box_count)
        throw ArgumentError(
            "Box geometry needs as many uppers as lowers and at least one box, not {} and {}",
            box_count,
            geometry.uppers.GetSize()
        );

    return {static_cast<uint32_t>(box_count), geometry.is_opaque};
}

AccelerationStructureBuildOptions DescribeBottomLevelOptions(const BottomLevelOptions& options)
{
    AccelerationStructureBuildOptions described = DescribeBuildOptions(options.build);
    described.allow_compaction = options.compact;
    return described;
}

bool IsSameShape(const TriangleGeometryDesc& built, const TriangleGeometryDesc& refitted)
{
    return built.vertex_count == refitted.vertex_count &&
           built.vertex_stride == refitted.vertex_stride &&
           built.index_format == refitted.index_format &&
           built.triangle_count == refitted.triangle_count && built.is_opaque == refitted.is_opaque;
}

bool IsSameShape(const BoxGeometryDesc& built, const BoxGeometryDesc& refitted)
{
    return built.box_count == refitted.box_count && built.is_opaque == refitted.is_opaque;
}

template <typename GeometryDesc>
bool IsSameShape(const std::vector<GeometryDesc>& built, const std::vector<GeometryDesc>& refitted)
{
    return std::equal(
        built.begin(),
        built.end(),
        refitted.begin(),
        refitted.end(),
        [](const GeometryDesc& first, const GeometryDesc& second) {
            return IsSameShape(first, second);
        }
    );
}

}  // namespace

AccelerationStructureBuildOptions DescribeBuildOptions(const AccelerationStructureOptions& options)
{
    const AccelerationStructureBuildPreference preference =
        options.preference == BuildPreference::FastTrace
            ? AccelerationStructureBuildPreference::FastTrace
            : AccelerationStructureBuildPreference::FastBuild;
    return {preference, options.allow_update};
}

void RequireUpdatable(const AccelerationStructureOptions& options)
{
    if (!options.allow_update)
        throw ArgumentError("Refitting needs an acceleration structure built with allow_update");
}

TriangleMeshDesc DescribeStructure(
    const std::vector<TriangleGeometry>& geometries,
    const BottomLevelOptions& options
)
{
    TriangleMeshDesc desc = {{}, DescribeBottomLevelOptions(options)};
    for (const TriangleGeometry& geometry : geometries)
        desc.geometries.push_back(DescribeTriangles(geometry));
    return desc;
}

BoxSetDesc DescribeStructure(
    const std::vector<BoxGeometry>& geometries,
    const BottomLevelOptions& options
)
{
    BoxSetDesc desc = {{}, DescribeBottomLevelOptions(options)};
    for (const BoxGeometry& geometry : geometries)
        desc.geometries.push_back(DescribeBoxes(geometry));
    return desc;
}

void RequireSameShape(const StructureDesc& built, const StructureDesc& refitted)
{
    const bool is_same_kind = built.index() == refitted.index();
    if (!is_same_kind)
        throw ArgumentError("A bottom level takes geometry of the kind it was built from");

    const bool is_same_shape = std::visit(
        [&](const auto& refitted_kind) {
            const auto& built_kind = std::get<std::decay_t<decltype(refitted_kind)>>(built);
            return IsSameShape(built_kind.geometries, refitted_kind.geometries);
        },
        refitted
    );
    if (!is_same_shape)
        throw ArgumentError("A bottom level takes geometries of the shapes it was built from");
}

BufferRange LocateArray(const AnyArray& array)
{
    return {array.GetBuffer().GetBackend(), array.GetOffset()};
}

std::vector<TriangleInput> LocateTriangles(
    const std::vector<TriangleGeometry>& geometries,
    const Device& device
)
{
    std::vector<TriangleInput> inputs;
    for (const TriangleGeometry& geometry : geometries)
    {
        RequireSameDevice(device, geometry.points.GetDevice());

        std::optional<BufferRange> indices;
        if (geometry.indices)
        {
            RequireSameDevice(device, geometry.indices->GetDevice());
            indices.emplace(LocateArray(*geometry.indices));
        }
        inputs.push_back({LocateArray(geometry.points), indices});
    }
    return inputs;
}

}  // namespace chrono_compute::graphics
