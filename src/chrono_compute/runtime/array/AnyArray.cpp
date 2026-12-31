// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/array/AnyArray.h"

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstring>
#include <limits>
#include <utility>

#include "StridedCopy_kernels.h"
#include "chrono_compute/runtime/array/ArrayShape.h"
#include "chrono_compute/runtime/array/tape/TapeRecording.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "chrono_compute/runtime/module/Launch.h"

namespace chrono_compute {

size_t CountElements(const std::vector<int32_t>& shape)
{
    size_t count = 1;
    for (int32_t extent : shape)
    {
        if (extent < 0)
            throw ArgumentError("An array cannot have a negative extent of {}", extent);
        count *= static_cast<size_t>(extent);
    }
    return count;
}

std::vector<int32_t> DescribeContiguousStrides(
    const std::vector<int32_t>& shape,
    size_t element_size
)
{
    std::vector<int32_t> strides(shape.size());
    int32_t stride = static_cast<int32_t>(element_size);
    for (int axis = static_cast<int>(shape.size()) - 1; axis >= 0; --axis)
    {
        strides[axis] = stride;
        stride *= shape[axis];
    }
    return strides;
}

namespace {

constexpr size_t max_dimension_count = 4;

struct ByteRange {
    int64_t first;
    int64_t end;
};

ByteRange MeasureBytes(
    const std::vector<int32_t>& shape,
    const std::vector<int32_t>& strides,
    size_t element_size,
    size_t offset
)
{
    const int64_t start = static_cast<int64_t>(offset);
    if (CountElements(shape) == 0)
        return {start, start};

    ByteRange range = {start, start + static_cast<int64_t>(element_size)};
    for (size_t axis = 0; axis < shape.size(); ++axis)
    {
        const int64_t reach = int64_t{shape[axis] - 1} * strides[axis];
        if (reach < 0)
            range.first += reach;
        else
            range.end += reach;
    }
    return range;
}

AnyArray SelectRange(const AnyArray& array, size_t offset, size_t count)
{
    const bool is_whole_array = offset == 0 && count == array.GetSize();
    if (is_whole_array)
        return array;

    if (array.GetShape().size() != 1)
        throw ArgumentError(
            "Element ranges of non-contiguous arrays need one dimension, not {}",
            array.GetShape().size()
        );
    const ArraySlice range = {static_cast<int32_t>(offset), static_cast<int32_t>(offset + count)};
    return array[{range}];
}

void CopyStrided(const AnyArray& target, const ElementLayout& source, const Stream& stream)
{
    if (target.GetSize() == 0)
        return;

    const int32_t element_count = static_cast<int32_t>(target.GetSize());
    const int32_t thread_count = LimitThreadCount(CopyElementWords.code, element_count);

    StridedCopy copy = {};
    copy.target = DescribeElements(target);
    copy.source = source;
    copy.element_size = static_cast<int32_t>(target.GetDtype().GetSize());
    copy.element_count = element_count;
    copy.thread_count = thread_count;

    const LaunchSize threads = thread_count;
    if (IsWordAligned(copy.target, copy.source, copy.element_size))
        Launch(CopyElementWords, threads, {copy}, stream);
    else
        Launch(CopyElementBytes, threads, {copy}, stream);
}

AnyArray StageOnDevice(const AnyArray& source, const Stream& stream)
{
    const AnyArray packed = source.Contiguous(source.GetDevice().GetStream());
    AnyArray staged = Empty(source.GetShape(), source.GetDtype(), stream.GetDevice());
    Copy(staged, packed, stream);
    return staged;
}

}  // namespace

AnyArray::AnyArray(
    Buffer buffer,
    const DataType& dtype,
    std::vector<int32_t> shape,
    std::vector<int32_t> strides,
    size_t offset
)
    : m_buffer(std::move(buffer)),
      m_dtype(dtype),
      m_shape(std::move(shape)),
      m_strides(std::move(strides)),
      m_offset(offset)
{
    const bool has_supported_dimensions = !m_shape.empty() && m_shape.size() <= max_dimension_count;
    if (!has_supported_dimensions)
        throw ArgumentError(
            "Arrays have one to {} dimensions but the shape has {}",
            max_dimension_count,
            m_shape.size()
        );

    if (m_strides.empty())
        m_strides = DescribeContiguousStrides(m_shape, m_dtype.GetSize());
    if (m_strides.size() != m_shape.size())
        throw ArgumentError(
            "Arrays need one byte stride per axis, not {} for {} axes",
            m_strides.size(),
            m_shape.size()
        );

    const ByteRange bytes = MeasureBytes(m_shape, m_strides, m_dtype.GetSize(), m_offset);
    const int64_t buffer_size = static_cast<int64_t>(m_buffer.GetSize());
    const bool fits_in_buffer = 0 <= bytes.first && bytes.end <= buffer_size &&
                                static_cast<int64_t>(m_offset) <= buffer_size;
    if (!fits_in_buffer)
        throw ArgumentError(
            "An array reaching bytes {} to {} does not fit in a buffer of {}",
            bytes.first,
            bytes.end,
            buffer_size
        );
}

const Device& AnyArray::GetDevice() const
{
    return m_buffer.GetDevice();
}

const DataType& AnyArray::GetDtype() const
{
    return m_dtype;
}

const std::vector<int32_t>& AnyArray::GetShape() const
{
    return m_shape;
}

const std::vector<int32_t>& AnyArray::GetStrides() const
{
    return m_strides;
}

size_t AnyArray::GetSize() const
{
    return CountElements(m_shape);
}

uint64_t AnyArray::GetPtr() const
{
    return m_buffer.GetAddress() + m_offset;
}

const Buffer& AnyArray::GetBuffer() const
{
    return m_buffer;
}

size_t AnyArray::GetOffset() const
{
    return m_offset;
}

bool AnyArray::IsContiguous() const
{
    return m_strides == DescribeContiguousStrides(m_shape, m_dtype.GetSize());
}

bool AnyArray::RequiresGrad() const
{
    return m_grad != nullptr;
}

bool AnyArray::RetainsGrad() const
{
    return m_retains_grad;
}

std::optional<AnyArray> AnyArray::GetGrad() const
{
    return m_grad ? std::optional<AnyArray>(*m_grad) : std::nullopt;
}

AnyArray AnyArray::WithGrad(const Stream& stream) const
{
    return WithGrad(ZerosLike(*this, stream));
}

AnyArray AnyArray::WithGrad(const AnyArray& grad) const
{
    if (!m_dtype.IsDifferentiable())
        throw ArgumentError("Arrays of {} have no gradient", m_dtype.GetName());
    if (IsAppendable())
        throw ArgumentError("Appendable arrays have no gradient");
    if (grad.GetDtype() != m_dtype || grad.GetShape() != m_shape)
        throw ArgumentError("A gradient needs the dtype and shape of its array");
    RequireSameDevice(GetDevice(), grad.GetDevice());

    AnyArray array = *this;
    array.m_grad = std::make_shared<const AnyArray>(grad.Detach());
    return array;
}

AnyArray AnyArray::WithRetainedGrad() const
{
    if (!RequiresGrad())
        throw ArgumentError("The array has no gradient to retain, create it with one");

    AnyArray array = *this;
    array.m_retains_grad = true;
    return array;
}

AnyArray AnyArray::Detach() const
{
    AnyArray array = *this;
    array.m_grad = nullptr;
    array.m_retains_grad = false;
    return array;
}

bool AnyArray::IsAppendable() const
{
    return m_count != nullptr;
}

std::optional<AnyArray> AnyArray::GetCount() const
{
    return m_count ? std::optional<AnyArray>(*m_count) : std::nullopt;
}

AnyArray AnyArray::WithCount(const Stream& stream) const
{
    constexpr size_t largest_capacity = std::numeric_limits<int32_t>::max() / 2;
    if (RequiresGrad())
        throw ArgumentError("Appendable arrays have no gradient");
    if (m_shape.size() != 1 || !IsContiguous())
        throw ArgumentError("Appendable arrays are contiguous and have one dimension");
    if (GetSize() == 0 || GetSize() > largest_capacity)
        throw ArgumentError(
            "Appendable arrays hold between 1 and {} elements, not {}", largest_capacity, GetSize()
        );
    if (m_dtype.GetSize() % sizeof(uint32_t) != 0)
        throw ArgumentError(
            "Appendable arrays take elements of whole 32 bit words, not {}", m_dtype.GetName()
        );
    RequireSameDevice(stream.GetDevice(), GetDevice());

    AnyArray array = *this;
    array.m_count = std::make_shared<const AnyArray>(Zeros({1}, dtype_for<int32_t>, stream));
    return array;
}

std::vector<HeldResource> AnyArray::GetHeldResources() const
{
    return m_held_resources ? *m_held_resources : std::vector<HeldResource>();
}

AnyArray AnyArray::WithHeldResources(std::vector<HeldResource> resources) const
{
    for (const HeldResource& resource : resources)
        RequireSameDevice(GetDevice(), chrono_compute::GetDevice(resource));

    AnyArray array = *this;
    array.m_held_resources = nullptr;
    if (!resources.empty())
        array.m_held_resources =
            std::make_shared<const std::vector<HeldResource>>(std::move(resources));
    return array;
}

AnyArray AnyArray::Contiguous(const Stream& stream) const
{
    if (IsContiguous())
        return *this;
    return Clone(*this, stream);
}

AnyArray AnyArray::To(const Stream& stream) const
{
    if (GetDevice() == stream.GetDevice())
        return *this;
    return Clone(*this, stream);
}

void AnyArray::Zero(const Stream& stream) const
{
    if (IsContiguous())
    {
        RecordOverwrite({*this, 0, GetSize()}, stream);
        const uint32_t zero = 0;
        m_buffer.Fill(m_offset, m_dtype.GetSize() * GetSize(), &zero, sizeof(zero), stream);
        return;
    }

    const std::vector<std::byte> zero_element(m_dtype.GetSize());
    Fill(zero_element.data(), stream);
}

void AnyArray::Fill(const void* value, const Stream& stream) const
{
    RecordOverwrite({*this, 0, GetSize()}, stream);

    const size_t element_size = m_dtype.GetSize();
    if (IsContiguous())
    {
        m_buffer.Fill(m_offset, element_size * GetSize(), value, element_size, stream);
        return;
    }

    const Buffer staged(GetDevice(), element_size);
    staged.Write(0, value, element_size, stream);

    ElementLayout repeated = DescribeElementLayout(GetPtr(), m_shape, m_strides);
    repeated.address = staged.GetAddress();
    std::fill(std::begin(repeated.strides), std::end(repeated.strides), 0);
    CopyStrided(*this, repeated, stream);
}

void AnyArray::Write(size_t offset, const void* values, size_t count, const Stream& stream) const
{
    RequireElementRange(offset, count, GetSize());

    const size_t element_size = m_dtype.GetSize();
    if (IsContiguous())
    {
        RecordOverwrite({*this, offset, count}, stream);
        m_buffer.Write(m_offset + element_size * offset, values, element_size * count, stream);
        return;
    }

    const AnyArray target = SelectRange(*this, offset, count);
    const AnyArray staged = EmptyLike(target);
    staged.Write(0, values, count, stream);
    Copy(target, staged, stream);
}

void AnyArray::Read(size_t offset, void* values, size_t count, const Stream& stream) const
{
    RequireElementRange(offset, count, GetSize());

    const size_t element_size = m_dtype.GetSize();
    if (IsContiguous())
    {
        m_buffer.Read(m_offset + element_size * offset, values, element_size * count, stream);
        return;
    }

    const AnyArray staged = SelectRange(Detach(), offset, count).Contiguous(stream);
    staged.Read(0, values, count, stream);
}

ArrayReadback AnyArray::ReadAsync(const Stream& stream) const
{
    const AnyArray packed = Detach().Contiguous(stream);
    const size_t byte_count = m_dtype.GetSize() * GetSize();
    return ArrayReadback(
        packed.GetBuffer().ReadAsync(packed.GetOffset(), byte_count, stream), m_dtype, m_shape
    );
}

AnyArray Empty(const std::vector<int32_t>& shape, const DataType& dtype, const Device& device)
{
    return AnyArray(Buffer(device, dtype.GetSize() * CountElements(shape)), dtype, shape);
}

AnyArray Zeros(const std::vector<int32_t>& shape, const DataType& dtype, const Stream& stream)
{
    AnyArray array = Empty(shape, dtype, stream.GetDevice());
    array.Zero(stream);
    return array;
}

AnyArray Ones(const std::vector<int32_t>& shape, const DataType& dtype, const Stream& stream)
{
    if (dtype.kind == ElementKind::Struct)
        throw ArgumentError(
            "Ones needs numeric elements, not a struct of {} bytes", dtype.GetSize()
        );

    std::vector<std::byte> value(dtype.GetSize());
    VisitScalarType(dtype.scalar_type, [&](auto scalar) {
        const decltype(scalar) one = 1;
        for (size_t component = 0; component < value.size(); component += sizeof(one))
            std::memcpy(value.data() + component, &one, sizeof(one));
    });

    return Full(shape, dtype, value.data(), stream);
}

AnyArray Full(
    const std::vector<int32_t>& shape,
    const DataType& dtype,
    const void* value,
    const Stream& stream
)
{
    AnyArray array = Empty(shape, dtype, stream.GetDevice());
    array.Fill(value, stream);
    return array;
}

AnyArray EmptyLike(const AnyArray& src)
{
    return Empty(src.GetShape(), src.GetDtype(), src.GetDevice());
}

AnyArray ZerosLike(const AnyArray& src, const Stream& stream)
{
    return Zeros(src.GetShape(), src.GetDtype(), stream);
}

AnyArray OnesLike(const AnyArray& src, const Stream& stream)
{
    return Ones(src.GetShape(), src.GetDtype(), stream);
}

AnyArray FullLike(const AnyArray& src, const void* value, const Stream& stream)
{
    return Full(src.GetShape(), src.GetDtype(), value, stream);
}

void Copy(
    const AnyArray& dest,
    const AnyArray& src,
    const Stream& stream,
    size_t dest_offset,
    size_t src_offset,
    const std::optional<size_t>& count
)
{
    RequireSameDevice(stream.GetDevice(), dest.GetDevice());
    if (dest.GetDtype() != src.GetDtype())
        throw ArgumentError("Copying needs arrays of the same dtype");

    const size_t copied = count.value_or(src.GetSize());
    RequireElementRange(src_offset, copied, src.GetSize());
    RequireElementRange(dest_offset, copied, dest.GetSize());
    RecordCopy({dest, dest_offset, copied}, {src, src_offset, copied}, stream);

    const size_t element_size = src.GetDtype().GetSize();
    if (dest.IsContiguous() && src.IsContiguous())
    {
        dest.GetBuffer().CopyFrom(
            src.GetBuffer(),
            src.GetOffset() + element_size * src_offset,
            dest.GetOffset() + element_size * dest_offset,
            element_size * copied,
            stream
        );
        return;
    }

    const AnyArray target = SelectRange(dest.Detach(), dest_offset, copied);
    const AnyArray source = SelectRange(src.Detach(), src_offset, copied);
    if (target.GetShape() != source.GetShape())
        throw ArgumentError(
            "Copying a non-contiguous array needs a source and target of one shape"
        );

    const bool is_local = source.GetDevice() == target.GetDevice();
    const AnyArray local = is_local ? source : StageOnDevice(source, stream);
    CopyStrided(target, DescribeElements(local), stream);
}

AnyArray Clone(const AnyArray& src, const Stream& stream)
{
    const AnyArray empty = Empty(src.GetShape(), src.GetDtype(), stream.GetDevice());
    if (const std::optional<AnyArray> count = src.GetCount())
    {
        const AnyArray clone = empty.WithCount(stream);
        Copy(clone, src, stream);
        Copy(*clone.GetCount(), *count, stream);
        return clone;
    }

    const AnyArray clone = src.RequiresGrad() ? empty.WithGrad(stream) : empty;
    Copy(clone, src, stream);

    const bool has_same_pointers = src.GetDevice() == clone.GetDevice();
    return has_same_pointers ? clone.WithHeldResources(src.GetHeldResources()) : clone;
}

ElementLayout DescribeElements(const AnyArray& array)
{
    return DescribeElementLayout(array.GetPtr(), array.GetShape(), array.GetStrides());
}

void RequireElementRange(size_t offset, size_t count, size_t size)
{
    const bool fits_in_array = offset <= size && count <= size - offset;
    if (!fits_in_array)
        throw ArgumentError(
            "The range of {} elements at offset {} overruns an array of {}", count, offset, size
        );
}

}  // namespace chrono_compute
