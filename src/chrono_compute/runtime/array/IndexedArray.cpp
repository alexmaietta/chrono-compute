// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/array/IndexedArray.h"

#include <algorithm>
#include <array>
#include <functional>
#include <iterator>
#include <numeric>
#include <utility>

#include "StridedCopy_kernels.h"
#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/array/tape/TapeRecording.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/device/TypedKernel.h"

namespace chrono_compute {

namespace {

void RequireIndexArray(const AnyArray& indices, const AnyArray& data)
{
    const bool is_index_array = indices.GetDtype() == dtype_for<int32_t> &&
                                indices.GetShape().size() == 1 && indices.IsContiguous();
    if (!is_index_array)
        throw ArgumentError(
            "Index arrays are contiguous one dimensional int32 arrays, not {} arrays of {} "
            "dimensions",
            indices.GetDtype().GetName(),
            indices.GetShape().size()
        );

    RequireSameDevice(data.GetDevice(), indices.GetDevice());
}

std::vector<std::optional<AnyArray>> PadIndices(
    std::vector<std::optional<AnyArray>> indices,
    const AnyArray& data
)
{
    const size_t dimension_count = data.GetShape().size();
    if (indices.size() > dimension_count)
        throw ArgumentError(
            "An array of {} dimensions takes at most {} index arrays, not {}",
            dimension_count,
            dimension_count,
            indices.size()
        );

    for (const std::optional<AnyArray>& axis_indices : indices)
    {
        if (axis_indices)
            RequireIndexArray(*axis_indices, data);
    }
    indices.resize(dimension_count);
    return indices;
}

std::vector<int32_t> MeasureShape(
    const AnyArray& data,
    const std::vector<std::optional<AnyArray>>& indices
)
{
    std::vector<int32_t> shape = data.GetShape();
    for (size_t axis = 0; axis < shape.size(); ++axis)
    {
        if (indices[axis])
            shape[axis] = static_cast<int32_t>(indices[axis]->GetSize());
    }
    return shape;
}

AnyArray CountUpAlongAxes(const std::vector<int32_t>& shape, const Stream& stream)
{
    const int32_t longest_axis = *std::max_element(shape.begin(), shape.end());
    std::vector<int32_t> positions(static_cast<size_t>(std::max(longest_axis, 1)));
    std::iota(positions.begin(), positions.end(), 0);
    return Array<int32_t>(positions, stream);
}

std::vector<AnyArray> ChooseLookups(
    const std::vector<std::optional<AnyArray>>& indices,
    const AnyArray& identity
)
{
    std::vector<AnyArray> lookups;
    for (const std::optional<AnyArray>& axis_indices : indices)
        lookups.push_back(axis_indices.value_or(identity));
    return lookups;
}

IndexedLayout DescribeIndexedLayout(
    const AnyArray& data,
    const std::vector<int32_t>& shape,
    const std::vector<AnyArray>& lookups,
    const AnyArray& identity
)
{
    const size_t padding = element_layout_dimension_count - shape.size();

    IndexedLayout layout = {DescribeElementLayout(data.GetPtr(), shape, data.GetStrides()), {}};
    std::fill(std::begin(layout.lookups), std::end(layout.lookups), identity.GetPtr());
    for (size_t axis = 0; axis < lookups.size(); ++axis)
        layout.lookups[padding + axis] = lookups[axis].GetPtr();
    return layout;
}

void LaunchIndexedCopy(IndexedCopy copy, const Stream& stream)
{
    if (copy.element_count == 0)
        return;

    copy.thread_count = LimitThreadCount(CopyIndexedWords.code, copy.element_count);

    const LaunchSize threads = copy.thread_count;
    if (IsWordAligned(copy.target.elements, copy.source.elements, copy.element_size))
        Launch(CopyIndexedWords, threads, {copy}, stream);
    else
        Launch(CopyIndexedBytes, threads, {copy}, stream);
}

}  // namespace

IndexedArray::IndexedArray(
    AnyArray data,
    std::vector<std::optional<AnyArray>> indices,
    const Stream& stream
)
    : m_data(std::move(data)),
      m_indices(PadIndices(std::move(indices), m_data)),
      m_shape(MeasureShape(m_data, m_indices)),
      m_identity(CountUpAlongAxes(m_shape, stream)),
      m_lookups(ChooseLookups(m_indices, m_identity))
{
}

const AnyArray& IndexedArray::GetData() const
{
    return m_data;
}

const std::vector<std::optional<AnyArray>>& IndexedArray::GetIndices() const
{
    return m_indices;
}

const std::vector<AnyArray>& IndexedArray::GetLookups() const
{
    return m_lookups;
}

const Device& IndexedArray::GetDevice() const
{
    return m_data.GetDevice();
}

const DataType& IndexedArray::GetDtype() const
{
    return m_data.GetDtype();
}

const std::vector<int32_t>& IndexedArray::GetShape() const
{
    return m_shape;
}

size_t IndexedArray::GetSize() const
{
    return std::accumulate(m_shape.begin(), m_shape.end(), size_t{1}, std::multiplies<>());
}

IndexedArray IndexedArray::Detach() const
{
    IndexedArray array = *this;
    array.m_data = m_data.Detach();
    return array;
}

AnyArray IndexedArray::Contiguous(const Stream& stream) const
{
    RequireSameDevice(GetDevice(), stream.GetDevice());
    RefuseGradients("copies of indexed arrays", {m_data});

    AnyArray packed = Empty(m_shape, GetDtype(), GetDevice());
    const std::vector<AnyArray> in_order(m_shape.size(), m_identity);

    IndexedCopy copy = {};
    copy.target = DescribeIndexedLayout(packed, m_shape, in_order, m_identity);
    copy.source = DescribeIndexedLayout(m_data, m_shape, m_lookups, m_identity);
    copy.element_size = static_cast<int32_t>(GetDtype().GetSize());
    copy.element_count = static_cast<int32_t>(GetSize());
    LaunchIndexedCopy(copy, stream);
    return packed;
}

void IndexedArray::Zero(const Stream& stream) const
{
    const std::vector<std::byte> zero(GetDtype().GetSize());
    Fill(zero.data(), stream);
}

void IndexedArray::Fill(const void* value, const Stream& stream) const
{
    RequireSameDevice(GetDevice(), stream.GetDevice());

    const size_t element_size = GetDtype().GetSize();
    const Buffer staged(GetDevice(), element_size);
    staged.Write(0, value, element_size, stream);

    const std::vector<int32_t> repeating(m_shape.size(), 0);
    Assign(AnyArray(staged, GetDtype(), m_shape, repeating), stream);
}

void IndexedArray::Assign(const AnyArray& values, const Stream& stream) const
{
    RequireSameDevice(GetDevice(), stream.GetDevice());
    if (values.GetDtype() != GetDtype())
        throw ArgumentError(
            "Assigning {} values to an indexed array of {}",
            values.GetDtype().GetName(),
            GetDtype().GetName()
        );
    if (values.GetShape() != m_shape)
        throw ArgumentError("Assigned values must match the shape of the indexed array");
    RefuseGradients("writes to indexed arrays", {m_data, values});

    const AnyArray local = values.To(stream);
    const std::vector<AnyArray> in_order(m_shape.size(), m_identity);

    IndexedCopy copy = {};
    copy.target = DescribeIndexedLayout(m_data, m_shape, m_lookups, m_identity);
    copy.source = DescribeIndexedLayout(local, m_shape, in_order, m_identity);
    copy.element_size = static_cast<int32_t>(GetDtype().GetSize());
    copy.element_count = static_cast<int32_t>(GetSize());
    LaunchIndexedCopy(copy, stream);
}

}  // namespace chrono_compute
