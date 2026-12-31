// SPDX-License-Identifier: BSD-3-Clause

#include <cstring>
#include <utility>

#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/module/Launch.h"
#include "chrono_compute/runtime/module/LaunchRecording.h"

namespace chrono_compute {

namespace {

template <typename Value>
void AppendBytes(std::vector<std::byte>& bytes, const Value* values, size_t count)
{
    const auto* first = reinterpret_cast<const std::byte*>(values);
    bytes.insert(bytes.end(), first, first + sizeof(Value) * count);
}

std::vector<std::byte> DescribeArrayView(const AnyArray& array)
{
    const uint64_t address = array.GetPtr();
    const std::vector<int32_t>& shape = array.GetShape();
    const std::vector<int32_t> strides = array.GetStrides();

    std::vector<std::byte> view;
    AppendBytes(view, &address, 1);
    AppendBytes(view, shape.data(), shape.size());
    AppendBytes(view, strides.data(), strides.size());
    return view;
}

std::vector<std::byte> DescribeIndexedArrayView(const IndexedArray& array)
{
    uint64_t indices[indexed_array_dimension_count] = {};
    int32_t shape[indexed_array_dimension_count] = {};
    for (size_t axis = 0; axis < array.GetShape().size(); ++axis)
    {
        indices[axis] = array.GetLookups()[axis].GetPtr();
        shape[axis] = array.GetShape()[axis];
    }

    std::vector<std::byte> view = DescribeArrayView(array.GetData());
    AppendBytes(view, indices, indexed_array_dimension_count);
    AppendBytes(view, shape, indexed_array_dimension_count);
    return view;
}

void RequireResourcesOnDevice(const std::vector<HeldResource>& resources, const Device& device)
{
    for (const HeldResource& resource : resources)
        RequireSameDevice(device, GetDevice(resource));
}

void AppendReachable(std::vector<HeldResource>& reachable, const HeldResource& resource)
{
    reachable.push_back(resource);
    if (const AnyArray* array = std::get_if<AnyArray>(&resource))
    {
        for (const HeldResource& held : array->GetHeldResources())
            AppendReachable(reachable, held);
    }
}

uint32_t FindTexturePaths(const DataType& dtype)
{
    const bool may_hold_views = dtype.kind == ElementKind::Struct;
    return may_hold_views ? any_texture_paths : no_texture_paths;
}

}  // namespace

const Device& GetDevice(const HeldResource& resource)
{
    if (const SpatialStructure* structure = std::get_if<SpatialStructure>(&resource))
        return structure->GetDevice();
    if (const AnyArray* array = std::get_if<AnyArray>(&resource))
        return array->GetDevice();
    return std::get<Texture>(resource).GetDevice();
}

std::vector<std::byte> DescribeGradArrayView(const AnyArray& array)
{
    std::vector<std::byte> view = DescribeArrayView(array);
    const size_t values_size = view.size();
    if (const std::optional<AnyArray> grad = array.GetGrad())
    {
        const std::vector<std::byte> grads = DescribeArrayView(*grad);
        view.insert(view.end(), grads.begin(), grads.end());
        if (array.RetainsGrad())
            view[values_size] |= std::byte{retained_grad_tag};
    }
    view.resize(2 * values_size);
    return view;
}

std::vector<std::byte> DescribeAppendArrayView(const AnyArray& array)
{
    std::vector<std::byte> view = DescribeArrayView(array);
    const uint64_t count_and_log[] = {array.GetCount()->GetPtr(), 0};
    AppendBytes(view, count_and_log, 2);
    return view;
}

KernelArgument::KernelArgument(const AnyArray& array, std::vector<HeldResource> resources)
    : m_type{ParameterKind::Array, array.GetDtype(), static_cast<int32_t>(array.GetShape().size())},
      m_bytes(DescribeArrayView(array)),
      m_source(array),
      m_resources(std::move(resources)),
      m_texture_paths(FindTexturePaths(array.GetDtype()))
{
    RequireResourcesOnDevice(m_resources, array.GetDevice());
}

KernelArgument::KernelArgument(const IndexedArray& array)
    : m_type{
          ParameterKind::IndexedArray,
          array.GetDtype(),
          static_cast<int32_t>(array.GetShape().size())
      },
      m_bytes(DescribeIndexedArrayView(array)),
      m_source(array),
      m_texture_paths(FindTexturePaths(array.GetDtype()))
{
}

template <typename View>
KernelArgument::KernelArgument(ParameterKind kind, const View& view, const Texture& texture)
    : KernelArgument(
          {kind, dtype_for<View>, 0, FindTexelEncoding(view.format)},
          &view,
          sizeof(view),
          {texture}
      )
{
    const bool holds_software_texels = (view.sampling & software_texels_flag) != 0;
    m_texture_paths = holds_software_texels ? software_texture_paths : hardware_texture_paths;
}

KernelArgument::KernelArgument(const Texture1D& texture)
    : KernelArgument(ParameterKind::Texture1D, Texture1DView(texture), texture)
{
}

KernelArgument::KernelArgument(const Texture2D& texture)
    : KernelArgument(ParameterKind::Texture2D, Texture2DView(texture), texture)
{
}

KernelArgument::KernelArgument(const Texture3D& texture)
    : KernelArgument(ParameterKind::Texture3D, Texture3DView(texture), texture)
{
}

KernelArgument::KernelArgument(const TextureCube& texture)
    : KernelArgument(ParameterKind::TextureCube, TextureCubeView(texture), texture)
{
}

KernelArgument::KernelArgument(const SpatialStructure& structure)
    : KernelArgument(structure.GetId())
{
    m_source = structure;
}

KernelArgument::KernelArgument(
    const ParameterType& type,
    const void* bytes,
    size_t size,
    std::vector<HeldResource> resources
)
    : m_type(type),
      m_bytes(size),
      m_resources(std::move(resources)),
      m_texture_paths(FindTexturePaths(type.dtype))
{
    if (size != type.GetSize())
        throw ArgumentError(
            "An argument of type {} needs {} bytes but was given {}",
            type.GetName(),
            type.GetSize(),
            size
        );

    if (!m_resources.empty())
        RequireResourcesOnDevice(m_resources, chrono_compute::GetDevice(m_resources.front()));

    std::memcpy(m_bytes.data(), bytes, size);
}

KernelArgument KernelArgument::PointTo(const AnyArray& array)
{
    const uint64_t address = array.GetPtr();
    KernelArgument argument({ParameterKind::Pointer, array.GetDtype()}, &address, sizeof(address));
    argument.m_source = array;
    return argument;
}

const ParameterType& KernelArgument::GetType() const
{
    return m_type;
}

const std::vector<std::byte>& KernelArgument::GetBytes() const
{
    return m_bytes;
}

std::optional<std::reference_wrapper<const AnyArray>> KernelArgument::FindArray() const
{
    if (const AnyArray* array = std::get_if<AnyArray>(&m_source))
        return *array;
    if (const IndexedArray* array = std::get_if<IndexedArray>(&m_source))
        return array->GetData();
    return std::nullopt;
}

const std::vector<HeldResource>& KernelArgument::GetResources() const
{
    return m_resources;
}

std::vector<HeldResource> KernelArgument::ListReachableResources() const
{
    std::vector<HeldResource> reachable;
    if (const auto array = FindArray())
    {
        for (const HeldResource& resource : array->get().GetHeldResources())
            AppendReachable(reachable, resource);
    }
    for (const HeldResource& resource : m_resources)
        AppendReachable(reachable, resource);
    return reachable;
}

std::vector<Texture> KernelArgument::GetTextures() const
{
    std::vector<Texture> textures;
    for (const HeldResource& resource : ListReachableResources())
    {
        if (const Texture* texture = std::get_if<Texture>(&resource))
            textures.push_back(*texture);
    }
    return textures;
}

std::optional<std::reference_wrapper<const SpatialStructure>> KernelArgument::FindStructure() const
{
    if (const SpatialStructure* structure = std::get_if<SpatialStructure>(&m_source))
        return *structure;
    return std::nullopt;
}

std::optional<Device> KernelArgument::GetDevice() const
{
    if (const auto structure = FindStructure())
        return structure->get().GetDevice();
    if (const auto array = FindArray())
        return array->get().GetDevice();
    if (!m_resources.empty())
        return chrono_compute::GetDevice(m_resources.front());
    return std::nullopt;
}

uint32_t KernelArgument::GetTexturePaths() const
{
    return m_texture_paths;
}

}  // namespace chrono_compute
