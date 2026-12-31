// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/vulkan/VulkanAccelerationStructure.h"

#include <cstddef>
#include <optional>
#include <utility>

namespace chrono_compute {

static_assert(
    sizeof(AccelerationStructureInstance) == sizeof(VkAccelerationStructureInstanceKHR),
    "AccelerationStructureInstance differs from Vulkan's instance layout"
);
static_assert(
    offsetof(AccelerationStructureInstance, bottom_level) ==
        offsetof(VkAccelerationStructureInstanceKHR, accelerationStructureReference),
    "AccelerationStructureInstance differs from Vulkan's instance layout"
);
static_assert(
    sizeof(BoxBounds) == sizeof(VkAabbPositionsKHR),
    "BoxBounds differs from Vulkan's box layout"
);
static_assert(
    static_cast<uint32_t>(AccelerationStructureInstanceFlags::DisableCulling) ==
            VK_GEOMETRY_INSTANCE_TRIANGLE_FACING_CULL_DISABLE_BIT_KHR &&
        static_cast<uint32_t>(AccelerationStructureInstanceFlags::FlipFacing) ==
            VK_GEOMETRY_INSTANCE_TRIANGLE_FLIP_FACING_BIT_KHR &&
        static_cast<uint32_t>(AccelerationStructureInstanceFlags::ForceOpaque) ==
            VK_GEOMETRY_INSTANCE_FORCE_OPAQUE_BIT_KHR &&
        static_cast<uint32_t>(AccelerationStructureInstanceFlags::ForceNonOpaque) ==
            VK_GEOMETRY_INSTANCE_FORCE_NO_OPAQUE_BIT_KHR,
    "AccelerationStructureInstanceFlags differ from Vulkan's instance flags"
);

namespace {

VkBuildAccelerationStructureFlagsKHR DescribeFlags(const AccelerationStructureBuildOptions& options)
{
    VkBuildAccelerationStructureFlagsKHR flags =
        options.preference == AccelerationStructureBuildPreference::FastTrace
            ? VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_TRACE_BIT_KHR
            : VK_BUILD_ACCELERATION_STRUCTURE_PREFER_FAST_BUILD_BIT_KHR;
    if (options.allow_update)
        flags |= VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_UPDATE_BIT_KHR;
    if (options.allow_compaction)
        flags |= VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR;
    return flags;
}

VkGeometryFlagsKHR DescribeOpacity(bool is_opaque)
{
    return is_opaque ? VK_GEOMETRY_OPAQUE_BIT_KHR : 0;
}

VkIndexType DescribeIndexType(TriangleIndexFormat format)
{
    switch (format)
    {
    case TriangleIndexFormat::None:
        return VK_INDEX_TYPE_NONE_KHR;
    case TriangleIndexFormat::UInt16:
        return VK_INDEX_TYPE_UINT16;
    case TriangleIndexFormat::UInt32:
        return VK_INDEX_TYPE_UINT32;
    }
    throw ArgumentError("Unknown triangle index format {}", static_cast<int>(format));
}

VkAccelerationStructureGeometryKHR DescribeTriangleGeometry(const TriangleGeometryDesc& desc)
{
    VkAccelerationStructureGeometryKHR geometry = {};
    geometry.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    geometry.geometryType = VK_GEOMETRY_TYPE_TRIANGLES_KHR;
    geometry.flags = DescribeOpacity(desc.is_opaque);

    VkAccelerationStructureGeometryTrianglesDataKHR& triangles = geometry.geometry.triangles;
    triangles.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_TRIANGLES_DATA_KHR;
    triangles.vertexFormat = VK_FORMAT_R32G32B32_SFLOAT;
    triangles.vertexStride = desc.vertex_stride;
    triangles.maxVertex = desc.vertex_count - 1;
    triangles.indexType = DescribeIndexType(desc.index_format);
    return geometry;
}

VkAccelerationStructureGeometryKHR DescribeBoxGeometry(const BoxGeometryDesc& desc)
{
    VkAccelerationStructureGeometryKHR geometry = {};
    geometry.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    geometry.geometryType = VK_GEOMETRY_TYPE_AABBS_KHR;
    geometry.flags = DescribeOpacity(desc.is_opaque);

    VkAccelerationStructureGeometryAabbsDataKHR& boxes = geometry.geometry.aabbs;
    boxes.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_AABBS_DATA_KHR;
    boxes.stride = sizeof(VkAabbPositionsKHR);
    return geometry;
}

VkAccelerationStructureBuildGeometryInfoKHR DescribeGeometryBuild(
    const VulkanAccelerationStructure::Shape& shape,
    const VulkanAccelerationStructure::Geometries& geometries
)
{
    VkAccelerationStructureBuildGeometryInfoKHR build = {};
    build.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_GEOMETRY_INFO_KHR;
    build.type = shape.type;
    build.flags = shape.flags;
    build.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_BUILD_KHR;
    build.geometryCount = static_cast<uint32_t>(geometries.size());
    build.pGeometries = geometries.data();
    return build;
}

VkAccelerationStructureBuildSizesInfoKHR MeasureBuild(
    const VulkanContext& context,
    const VulkanAccelerationStructure::Shape& shape
)
{
    const VkAccelerationStructureBuildGeometryInfoKHR build =
        DescribeGeometryBuild(shape, shape.geometries);

    VkAccelerationStructureBuildSizesInfoKHR sizes = {};
    sizes.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_BUILD_SIZES_INFO_KHR;
    context.GetRayTracingFunctions().get_build_sizes(
        context.GetDevice(),
        VK_ACCELERATION_STRUCTURE_BUILD_TYPE_DEVICE_KHR,
        &build,
        shape.primitive_counts.data(),
        &sizes
    );
    return sizes;
}

std::optional<VulkanHandle<VkQueryPool>> CreateCompactedSizeQuery(
    VkDevice device,
    VkBuildAccelerationStructureFlagsKHR flags
)
{
    const bool allows_compaction = flags & VK_BUILD_ACCELERATION_STRUCTURE_ALLOW_COMPACTION_BIT_KHR;
    if (!allows_compaction)
        return std::nullopt;

    VkQueryPoolCreateInfo info = {};
    info.sType = VK_STRUCTURE_TYPE_QUERY_POOL_CREATE_INFO;
    info.queryType = VK_QUERY_TYPE_ACCELERATION_STRUCTURE_COMPACTED_SIZE_KHR;
    info.queryCount = 1;

    VkQueryPool pool = VK_NULL_HANDLE;
    Check(vkCreateQueryPool(device, &info, nullptr, &pool), "Creating a compacted size query");
    return std::optional<VulkanHandle<VkQueryPool>>(
        std::in_place, device, pool, vkDestroyQueryPool
    );
}

VkDeviceAddress AlignUp(VkDeviceAddress address, VkDeviceSize alignment)
{
    return (address + alignment - 1) / alignment * alignment;
}

VulkanHandle<VkAccelerationStructureKHR> CreateStructure(
    const VulkanContext& context,
    const VulkanBuffer& storage,
    VkAccelerationStructureTypeKHR type
)
{
    const VulkanRayTracingFunctions& functions = context.GetRayTracingFunctions();
    const VkDevice device = context.GetDevice();

    VkAccelerationStructureCreateInfoKHR create = {};
    create.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_CREATE_INFO_KHR;
    create.buffer = storage.GetHandle();
    create.size = storage.GetSize();
    create.type = type;

    VkAccelerationStructureKHR structure = VK_NULL_HANDLE;
    const VkResult result =
        functions.create_acceleration_structure(device, &create, nullptr, &structure);
    Check(result, "Creating an acceleration structure");
    return {device, structure, functions.destroy_acceleration_structure};
}

VkDeviceAddress ReadAddress(const VulkanContext& context, VkAccelerationStructureKHR structure)
{
    VkAccelerationStructureDeviceAddressInfoKHR address = {};
    address.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_DEVICE_ADDRESS_INFO_KHR;
    address.accelerationStructure = structure;
    return context.GetRayTracingFunctions().get_acceleration_structure_address(
        context.GetDevice(), &address
    );
}

}  // namespace

std::unique_ptr<VulkanAccelerationStructure> VulkanAccelerationStructure::CreateTriangles(
    std::shared_ptr<const VulkanContext> context,
    const TriangleMeshDesc& desc
)
{
    Shape shape = {
        {desc.geometries, desc.options},
        VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
        DescribeFlags(desc.options)
    };
    for (const TriangleGeometryDesc& geometry : desc.geometries)
    {
        shape.geometries.push_back(DescribeTriangleGeometry(geometry));
        shape.primitive_counts.push_back(geometry.triangle_count);
    }

    return CreateForShape(std::move(context), std::move(shape));
}

std::unique_ptr<VulkanAccelerationStructure> VulkanAccelerationStructure::CreateBoxes(
    std::shared_ptr<const VulkanContext> context,
    const BoxSetDesc& desc
)
{
    Shape shape = {
        {desc.geometries, desc.options},
        VK_ACCELERATION_STRUCTURE_TYPE_BOTTOM_LEVEL_KHR,
        DescribeFlags(desc.options)
    };
    for (const BoxGeometryDesc& geometry : desc.geometries)
    {
        shape.geometries.push_back(DescribeBoxGeometry(geometry));
        shape.primitive_counts.push_back(geometry.box_count);
    }

    return CreateForShape(std::move(context), std::move(shape));
}

std::unique_ptr<VulkanAccelerationStructure> VulkanAccelerationStructure::CreateInstances(
    std::shared_ptr<const VulkanContext> context,
    const InstanceListDesc& desc
)
{
    VkAccelerationStructureGeometryKHR geometry = {};
    geometry.sType = VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_KHR;
    geometry.geometryType = VK_GEOMETRY_TYPE_INSTANCES_KHR;
    geometry.geometry.instances.sType =
        VK_STRUCTURE_TYPE_ACCELERATION_STRUCTURE_GEOMETRY_INSTANCES_DATA_KHR;

    Shape shape = {
        {InstanceCount{desc.instance_count}, desc.options},
        VK_ACCELERATION_STRUCTURE_TYPE_TOP_LEVEL_KHR,
        DescribeFlags(desc.options),
        {geometry},
        {desc.instance_count}
    };
    return CreateForShape(std::move(context), std::move(shape));
}

std::unique_ptr<VulkanAccelerationStructure> VulkanAccelerationStructure::CreateCopy(
    const VulkanAccelerationStructure& source,
    AccelerationStructureCopyMode mode
)
{
    return std::unique_ptr<VulkanAccelerationStructure>(new VulkanAccelerationStructure(
        source.m_context, source.m_shape, source.m_sizes, source.MeasureCopy(mode)
    ));
}

std::unique_ptr<VulkanAccelerationStructure> VulkanAccelerationStructure::CreateForShape(
    std::shared_ptr<const VulkanContext> context,
    Shape shape
)
{
    const VkAccelerationStructureBuildSizesInfoKHR sizes = MeasureBuild(*context, shape);
    return std::unique_ptr<VulkanAccelerationStructure>(new VulkanAccelerationStructure(
        std::move(context), std::move(shape), sizes, sizes.accelerationStructureSize
    ));
}

VulkanAccelerationStructure::VulkanAccelerationStructure(
    std::shared_ptr<const VulkanContext> context,
    Shape shape,
    const VkAccelerationStructureBuildSizesInfoKHR& sizes,
    VkDeviceSize storage_size
)
    : m_context(std::move(context)),
      m_shape(std::move(shape)),
      m_sizes(sizes),
      m_storage(
          m_context,
          {storage_size, MemoryType::DeviceLocal},
          VK_BUFFER_USAGE_ACCELERATION_STRUCTURE_STORAGE_BIT_KHR
      ),
      m_structure(CreateStructure(*m_context, m_storage, m_shape.type)),
      m_address(ReadAddress(*m_context, m_structure.Get())),
      m_compacted_size_query(CreateCompactedSizeQuery(m_context->GetDevice(), m_shape.flags))
{
}

uint64_t VulkanAccelerationStructure::GetHandle() const
{
    return m_address;
}

size_t VulkanAccelerationStructure::GetMemorySize() const
{
    return m_storage.GetSize();
}

size_t VulkanAccelerationStructure::GetScratchSize(AccelerationStructureBuildMode mode) const
{
    const VkDeviceSize scratch = mode == AccelerationStructureBuildMode::Build
                                     ? m_sizes.buildScratchSize
                                     : m_sizes.updateScratchSize;
    const VkDeviceSize alignment_slack = m_context->GetScratchAlignment();
    return scratch + alignment_slack;
}

size_t VulkanAccelerationStructure::GetCompactedSize() const
{
    VkDeviceSize compacted_size = 0;
    const VkQueryResultFlags flags = VK_QUERY_RESULT_64_BIT | VK_QUERY_RESULT_WAIT_BIT;
    const VkResult result = vkGetQueryPoolResults(
        m_context->GetDevice(),
        GetCompactedSizeQuery(),
        0,
        1,
        sizeof(compacted_size),
        &compacted_size,
        sizeof(compacted_size),
        flags
    );
    Check(result, "Reading the compacted size of an acceleration structure");
    return compacted_size;
}

VkAccelerationStructureKHR VulkanAccelerationStructure::GetStructure() const
{
    return m_structure.Get();
}

VkQueryPool VulkanAccelerationStructure::GetCompactedSizeQuery() const
{
    if (!m_compacted_size_query)
        throw ArgumentError("Compacting an acceleration structure built without allow_compaction");
    return m_compacted_size_query->Get();
}

VulkanAccelerationStructure::Geometries VulkanAccelerationStructure::DescribeTriangles(
    const std::vector<TriangleInput>& inputs
) const
{
    m_shape.contents.RequireMatchingInputs(inputs);

    Geometries geometries = m_shape.geometries;
    for (size_t index = 0; index < inputs.size(); ++index)
    {
        VkAccelerationStructureGeometryTrianglesDataKHR& triangles =
            geometries[index].geometry.triangles;
        const TriangleInput& input = inputs[index];
        triangles.vertexData.deviceAddress = input.vertices.GetDeviceAddress();
        if (input.indices)
            triangles.indexData.deviceAddress = input.indices->GetDeviceAddress();
    }
    return geometries;
}

VulkanAccelerationStructure::Geometries VulkanAccelerationStructure::DescribeBoxes(
    const std::vector<BufferRange>& inputs
) const
{
    m_shape.contents.RequireMatchingInputs(inputs);

    Geometries geometries = m_shape.geometries;
    for (size_t index = 0; index < inputs.size(); ++index)
        geometries[index].geometry.aabbs.data.deviceAddress = inputs[index].GetDeviceAddress();
    return geometries;
}

VulkanAccelerationStructure::Geometries VulkanAccelerationStructure::DescribeInstances(
    const BufferRange& instances
) const
{
    m_shape.contents.RequireMatchingInputs(instances);

    Geometries geometries = m_shape.geometries;
    geometries[0].geometry.instances.data.deviceAddress = instances.GetDeviceAddress();
    return geometries;
}

VkAccelerationStructureBuildGeometryInfoKHR VulkanAccelerationStructure::DescribeBuild(
    const Geometries& geometries,
    const BufferRange& scratch,
    AccelerationStructureBuildMode mode
) const
{
    m_shape.contents.RequireBuildable(*this, m_sizes.accelerationStructureSize, scratch, mode);

    VkAccelerationStructureBuildGeometryInfoKHR build = DescribeGeometryBuild(m_shape, geometries);
    build.dstAccelerationStructure = m_structure.Get();
    build.scratchData.deviceAddress =
        AlignUp(scratch.GetDeviceAddress(), m_context->GetScratchAlignment());
    if (mode == AccelerationStructureBuildMode::Build)
        return build;

    build.mode = VK_BUILD_ACCELERATION_STRUCTURE_MODE_UPDATE_KHR;
    build.srcAccelerationStructure = m_structure.Get();
    return build;
}

std::vector<VkAccelerationStructureBuildRangeInfoKHR> VulkanAccelerationStructure::
    DescribeRanges() const
{
    std::vector<VkAccelerationStructureBuildRangeInfoKHR> ranges;
    for (uint32_t primitive_count : m_shape.primitive_counts)
    {
        VkAccelerationStructureBuildRangeInfoKHR range = {};
        range.primitiveCount = primitive_count;
        ranges.push_back(range);
    }
    return ranges;
}

VkCopyAccelerationStructureInfoKHR VulkanAccelerationStructure::DescribeCopy(
    const VulkanAccelerationStructure& source,
    AccelerationStructureCopyMode mode
) const
{
    RequireRoomForCopy(source, mode);

    VkCopyAccelerationStructureInfoKHR copy = {};
    copy.sType = VK_STRUCTURE_TYPE_COPY_ACCELERATION_STRUCTURE_INFO_KHR;
    copy.src = source.GetStructure();
    copy.dst = m_structure.Get();
    copy.mode = mode == AccelerationStructureCopyMode::Compact
                    ? VK_COPY_ACCELERATION_STRUCTURE_MODE_COMPACT_KHR
                    : VK_COPY_ACCELERATION_STRUCTURE_MODE_CLONE_KHR;
    return copy;
}

}  // namespace chrono_compute
