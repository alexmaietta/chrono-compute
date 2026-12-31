// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/metal/MetalAccelerationStructure.h"

#include <utility>
#include <variant>

#include "chrono_compute/runtime/backends/metal/kernels/InstanceDescriptors.h"
#include "chrono_compute/runtime/core/Error.h"

namespace chrono_compute {

static_assert(
    sizeof(metal::InstanceRecord) == sizeof(AccelerationStructureInstance),
    "InstanceRecord differs from AccelerationStructureInstance"
);
static_assert(
    sizeof(metal::InstanceDescriptor) ==
        sizeof(MTL::IndirectAccelerationStructureInstanceDescriptor),
    "InstanceDescriptor differs from Metal's instance layout"
);
static_assert(
    sizeof(BoxBounds) == sizeof(MTL::AxisAlignedBoundingBox),
    "BoxBounds differs from Metal's box layout"
);
static_assert(
    static_cast<uint32_t>(AccelerationStructureInstanceFlags::DisableCulling) ==
            MTL::AccelerationStructureInstanceOptionDisableTriangleCulling &&
        static_cast<uint32_t>(AccelerationStructureInstanceFlags::FlipFacing) ==
            MTL::AccelerationStructureInstanceOptionTriangleFrontFacingWindingCounterClockwise &&
        static_cast<uint32_t>(AccelerationStructureInstanceFlags::ForceOpaque) ==
            MTL::AccelerationStructureInstanceOptionOpaque &&
        static_cast<uint32_t>(AccelerationStructureInstanceFlags::ForceNonOpaque) ==
            MTL::AccelerationStructureInstanceOptionNonOpaque,
    "AccelerationStructureInstanceFlags differ from Metal's instance options"
);

namespace {

using Inputs = MetalAccelerationStructure::Inputs;
using GeometryDescriptor = NS::SharedPtr<MTL4::AccelerationStructureGeometryDescriptor>;

constexpr uint64_t scratch_alignment = 256;

MTL::AccelerationStructureUsage DescribeUsage(const AccelerationStructureBuildOptions& options)
{
    MTL::AccelerationStructureUsage usage =
        options.preference == AccelerationStructureBuildPreference::FastTrace
            ? MTL::AccelerationStructureUsagePreferFastIntersection
            : MTL::AccelerationStructureUsagePreferFastBuild;
    if (options.allow_update)
        usage |= MTL::AccelerationStructureUsageRefit;
    return usage;
}

MTL::IndexType DescribeIndexType(TriangleIndexFormat format)
{
    return format == TriangleIndexFormat::UInt16 ? MTL::IndexTypeUInt16 : MTL::IndexTypeUInt32;
}

NS::SharedPtr<MTL4::AccelerationStructureTriangleGeometryDescriptor> DescribeGeometry(
    const TriangleGeometryDesc& geometry
)
{
    auto desc =
        NS::TransferPtr(MTL4::AccelerationStructureTriangleGeometryDescriptor::alloc()->init());
    desc->setVertexFormat(MTL::AttributeFormatFloat3);
    desc->setVertexStride(geometry.vertex_stride);
    desc->setIndexType(DescribeIndexType(geometry.index_format));
    desc->setTriangleCount(geometry.triangle_count);
    desc->setOpaque(geometry.is_opaque);
    return desc;
}

NS::SharedPtr<MTL4::AccelerationStructureBoundingBoxGeometryDescriptor> DescribeGeometry(
    const BoxGeometryDesc& geometry
)
{
    auto desc =
        NS::TransferPtr(MTL4::AccelerationStructureBoundingBoxGeometryDescriptor::alloc()->init());
    desc->setBoundingBoxStride(sizeof(BoxBounds));
    desc->setBoundingBoxCount(geometry.box_count);
    desc->setOpaque(geometry.is_opaque);
    return desc;
}

template <typename Geometry>
GeometryDescriptor ShareGeometry(const NS::SharedPtr<Geometry>& geometry)
{
    return NS::RetainPtr<MTL4::AccelerationStructureGeometryDescriptor>(geometry.get());
}

Inputs DescribePrimitives(
    const std::vector<GeometryDescriptor>& geometries,
    const AccelerationStructureBuildOptions& options
)
{
    std::vector<const NS::Object*> objects;
    for (const GeometryDescriptor& geometry : geometries)
        objects.push_back(geometry.get());

    const auto desc =
        NS::TransferPtr(MTL4::PrimitiveAccelerationStructureDescriptor::alloc()->init());
    desc->setGeometryDescriptors(NS::Array::array(objects.data(), objects.size()));
    desc->setUsage(DescribeUsage(options));
    return NS::RetainPtr<MTL4::AccelerationStructureDescriptor>(desc.get());
}

template <typename Geometry>
Inputs DescribeEmptyInputs(
    const std::vector<Geometry>& geometries,
    const AccelerationStructureBuildOptions& options
)
{
    std::vector<GeometryDescriptor> described;
    for (const Geometry& geometry : geometries)
        described.push_back(ShareGeometry(DescribeGeometry(geometry)));
    return DescribePrimitives(described, options);
}

NS::SharedPtr<MTL4::InstanceAccelerationStructureDescriptor> DescribeInstanceList(
    InstanceCount count,
    const AccelerationStructureBuildOptions& options
)
{
    auto desc = NS::TransferPtr(MTL4::InstanceAccelerationStructureDescriptor::alloc()->init());
    desc->setInstanceCount(count.value);
    desc->setInstanceDescriptorStride(sizeof(metal::InstanceDescriptor));
    desc->setInstanceDescriptorType(MTL::AccelerationStructureInstanceDescriptorTypeIndirect);
    desc->setInstanceTransformationMatrixLayout(MTL::MatrixLayoutColumnMajor);
    desc->setUsage(DescribeUsage(options));
    return desc;
}

Inputs DescribeEmptyInputs(InstanceCount count, const AccelerationStructureBuildOptions& options)
{
    return NS::RetainPtr<MTL4::AccelerationStructureDescriptor>(
        DescribeInstanceList(count, options).get()
    );
}

MTL::AccelerationStructureSizes MeasureBuild(
    const MetalContext& context,
    const AccelerationStructureShape& shape
)
{
    const MetalPool pool;
    const Inputs inputs = std::visit(
        [&](const auto& contents) { return DescribeEmptyInputs(contents, shape.GetOptions()); },
        shape.GetContents()
    );
    return context.GetDevice().accelerationStructureSizes(inputs.get());
}

NS::SharedPtr<MTL::AccelerationStructure> CreateStructure(const MetalContext& context, size_t size)
{
    const MetalPool pool;
    auto structure = NS::TransferPtr(context.GetDevice().newAccelerationStructure(size));
    if (!structure)
        throw OutOfMemoryError(
            "{} could not allocate an acceleration structure of {} bytes", context.GetAlias(), size
        );
    context.AddMemory(*structure.get());
    return structure;
}

MTL4::BufferRange AlignScratch(const BufferRange& scratch)
{
    const uint64_t end = scratch.buffer.GetDeviceAddress() + scratch.buffer.GetSize();
    const uint64_t start = (scratch.GetDeviceAddress() + scratch_alignment - 1) /
                           scratch_alignment * scratch_alignment;
    return {start, end - start};
}

MTL4::BufferRange DescribeRange(const BufferRange& input)
{
    return {input.GetDeviceAddress(), input.buffer.GetSize() - input.offset};
}

}  // namespace

std::unique_ptr<MetalAccelerationStructure> MetalAccelerationStructure::Create(
    std::shared_ptr<const MetalContext> context,
    const AccelerationStructureShape& shape
)
{
    const MTL::AccelerationStructureSizes sizes = MeasureBuild(*context, shape);
    return std::unique_ptr<MetalAccelerationStructure>(new MetalAccelerationStructure(
        std::move(context), shape, sizes, sizes.accelerationStructureSize
    ));
}

std::unique_ptr<MetalAccelerationStructure> MetalAccelerationStructure::CreateCopy(
    const MetalAccelerationStructure& source,
    AccelerationStructureCopyMode mode
)
{
    return std::unique_ptr<MetalAccelerationStructure>(new MetalAccelerationStructure(
        source.m_context, source.m_shape, source.m_sizes, source.MeasureCopy(mode)
    ));
}

MetalAccelerationStructure::MetalAccelerationStructure(
    std::shared_ptr<const MetalContext> context,
    const AccelerationStructureShape& shape,
    const MTL::AccelerationStructureSizes& sizes,
    size_t storage_size
)
    : m_context(std::move(context)),
      m_shape(shape),
      m_sizes(sizes),
      m_structure(CreateStructure(*m_context, storage_size)),
      m_entry(m_context, {sizeof(MTL::ResourceID), MemoryType::Upload})
{
    const MTL::ResourceID entry = m_structure->gpuResourceID();
    m_entry.Write(0, &entry, sizeof(entry));

    if (const auto* count = std::get_if<InstanceCount>(&m_shape.GetContents()))
        m_instance_descriptors.emplace(
            m_context,
            BufferDesc{count->value * sizeof(metal::InstanceDescriptor), MemoryType::DeviceLocal}
        );
    if (m_shape.GetOptions().allow_compaction)
        m_compacted_size.emplace(m_context, BufferDesc{sizeof(uint64_t), MemoryType::ReadBack});
}

MetalAccelerationStructure::~MetalAccelerationStructure()
{
    m_context->RemoveMemory(*m_structure.get());
}

uint64_t MetalAccelerationStructure::GetHandle() const
{
    return m_entry.GetDeviceAddress();
}

size_t MetalAccelerationStructure::GetMemorySize() const
{
    return m_structure->size();
}

size_t MetalAccelerationStructure::GetScratchSize(AccelerationStructureBuildMode mode) const
{
    const size_t scratch = mode == AccelerationStructureBuildMode::Build
                               ? m_sizes.buildScratchBufferSize
                               : m_sizes.refitScratchBufferSize;
    return scratch + scratch_alignment;
}

size_t MetalAccelerationStructure::GetCompactedSize() const
{
    uint64_t size = 0;
    RequireCompactedSize().Read(0, &size, sizeof(size));
    return size;
}

const MTL::AccelerationStructure& MetalAccelerationStructure::GetStructure() const
{
    return *m_structure.get();
}

uint64_t MetalAccelerationStructure::LocateInstanceDescriptors() const
{
    return m_instance_descriptors.value().GetDeviceAddress();
}

uint32_t MetalAccelerationStructure::CountInstances(const BufferRange& instances) const
{
    return m_shape.RequireMatchingInputs(instances).value;
}

Inputs MetalAccelerationStructure::DescribeTriangles(const std::vector<TriangleInput>& inputs) const
{
    const MetalPool pool;
    const auto& geometries = m_shape.RequireMatchingInputs(inputs);

    std::vector<GeometryDescriptor> described;
    for (size_t index = 0; index < inputs.size(); ++index)
    {
        const auto geometry = DescribeGeometry(geometries[index]);
        geometry->setVertexBuffer(DescribeRange(inputs[index].vertices));
        if (inputs[index].indices)
            geometry->setIndexBuffer(DescribeRange(*inputs[index].indices));
        described.push_back(ShareGeometry(geometry));
    }
    return DescribePrimitives(described, m_shape.GetOptions());
}

Inputs MetalAccelerationStructure::DescribeBoxes(const std::vector<BufferRange>& boxes) const
{
    const MetalPool pool;
    const auto& geometries = m_shape.RequireMatchingInputs(boxes);

    std::vector<GeometryDescriptor> described;
    for (size_t index = 0; index < boxes.size(); ++index)
    {
        const auto geometry = DescribeGeometry(geometries[index]);
        geometry->setBoundingBoxBuffer(DescribeRange(boxes[index]));
        described.push_back(ShareGeometry(geometry));
    }
    return DescribePrimitives(described, m_shape.GetOptions());
}

Inputs MetalAccelerationStructure::DescribeInstances() const
{
    const MetalBuffer& descriptors = m_instance_descriptors.value();
    const auto desc =
        DescribeInstanceList(std::get<InstanceCount>(m_shape.GetContents()), m_shape.GetOptions());
    desc->setInstanceDescriptorBuffer({descriptors.GetDeviceAddress(), descriptors.GetSize()});
    return NS::RetainPtr<MTL4::AccelerationStructureDescriptor>(desc.get());
}

MetalStructureBuild MetalAccelerationStructure::DescribeBuild(
    Inputs inputs,
    const BufferRange& scratch,
    AccelerationStructureBuildMode mode
) const
{
    m_shape.RequireBuildable(*this, m_sizes.accelerationStructureSize, scratch, mode);
    return {GetStructure(), std::move(inputs), AlignScratch(scratch), mode};
}

MetalStructureCopy MetalAccelerationStructure::DescribeCopy(
    const MetalAccelerationStructure& source,
    AccelerationStructureCopyMode mode
) const
{
    RequireRoomForCopy(source, mode);
    return {source.GetStructure(), GetStructure(), mode};
}

MetalCompactedSizeWrite MetalAccelerationStructure::DescribeCompactedSizeWrite() const
{
    const MetalBuffer& target = RequireCompactedSize();
    return {GetStructure(), {target.GetDeviceAddress(), target.GetSize()}};
}

const MetalBuffer& MetalAccelerationStructure::RequireCompactedSize() const
{
    if (!m_compacted_size)
        throw ArgumentError("Compacting an acceleration structure built without allow_compaction");
    return *m_compacted_size;
}

}  // namespace chrono_compute
