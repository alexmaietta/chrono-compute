// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <algorithm>
#include <array>
#include <cstddef>
#include <cstdint>
#include <optional>
#include <type_traits>
#include <utility>
#include <vector>

#include "chrono_compute/runtime/array/AnyArray.h"
#include "chrono_compute/runtime/array/AppendArrayView.h"
#include "chrono_compute/runtime/array/GradArrayView.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/runtime/types/DevicePointer.h"

namespace chrono_compute {

template <typename View>
struct StructArguments;

template <typename T, int N = 1>
class Array {
    static_assert(std::is_trivially_copyable_v<T>, "Array elements are copied as bytes");
    static_assert(N >= 1 && N <= 4, "Arrays have one to four dimensions");

  public:
    using Shape = std::array<int32_t, N>;

    Array(Buffer buffer, const Shape& shape)
        : m_array(std::move(buffer), dtype_for<T>, {shape.begin(), shape.end()})
    {
    }

    explicit Array(AnyArray array)
        : m_array(std::move(array))
    {
        if (!Matches(m_array))
            throw ArgumentError(
                "Expected a {}D {} array, not a {}D {} array",
                N,
                dtype_for<T>.GetName(),
                m_array.GetShape().size(),
                m_array.GetDtype().GetName()
            );
    }

    Array(const std::vector<T>& values, const Stream& stream)
        : Array(Empty({static_cast<int32_t>(values.size())}, dtype_for<T>, stream.GetDevice()))
    {
        static_assert(N == 1, "Arrays built from a list of values have one dimension");
        Assign(values, stream);
    }

    Array(const std::vector<T>& values, const Shape& shape, const Stream& stream)
        : Array(Empty({shape.begin(), shape.end()}, dtype_for<T>, stream.GetDevice()))
    {
        Assign(values, stream);
    }

    template <typename View, std::enable_if_t<std::is_same_v<View, T>, int> = 0>
    Array(const std::vector<StructArguments<View>>& values, const Stream& stream);

    static bool Matches(const AnyArray& array)
    {
        return array.GetDtype() == dtype_for<T> && array.GetShape().size() == N;
    }

    const Device& GetDevice() const
    {
        return m_array.GetDevice();
    }

    Shape GetShape() const
    {
        return ToShape(m_array.GetShape());
    }

    Shape GetStrides() const
    {
        return ToShape(m_array.GetStrides());
    }

    size_t GetSize() const
    {
        return m_array.GetSize();
    }

    DevicePointer<T> GetPtr() const
    {
        return {m_array.GetPtr()};
    }

    const Buffer& GetBuffer() const
    {
        return m_array.GetBuffer();
    }

    size_t GetOffset() const
    {
        return m_array.GetOffset();
    }

    bool IsContiguous() const
    {
        return m_array.IsContiguous();
    }

    bool RequiresGrad() const
    {
        return m_array.RequiresGrad();
    }

    bool RetainsGrad() const
    {
        return m_array.RetainsGrad();
    }

    std::optional<Array> GetGrad() const
    {
        const std::optional<AnyArray> grad = m_array.GetGrad();
        return grad ? std::optional<Array>(Array(*grad)) : std::nullopt;
    }

    Array WithGrad(const Stream& stream) const
    {
        return Array(m_array.WithGrad(stream));
    }

    Array WithGrad(const Array& grad) const
    {
        return Array(m_array.WithGrad(grad.m_array));
    }

    Array WithRetainedGrad() const
    {
        return Array(m_array.WithRetainedGrad());
    }

    Array Detach() const
    {
        return Array(m_array.Detach());
    }

    bool IsAppendable() const
    {
        return m_array.IsAppendable();
    }

    std::optional<Array<int32_t>> GetCount() const;

    Array WithCount(const Stream& stream) const
    {
        return Array(m_array.WithCount(stream));
    }

    operator const AnyArray&() const
    {
        return m_array;
    }

    Array operator[](const ArraySlice& rows) const
    {
        return Array(m_array[{rows}]);
    }

    operator ArrayView<T, N>() const
    {
        const Shape shape = GetShape();
        const Shape strides = GetStrides();

        ArrayView<T, N> view = {};
        view.data = GetPtr();
        std::copy(shape.begin(), shape.end(), view.shape);
        std::copy(strides.begin(), strides.end(), view.strides);
        return view;
    }

    operator GradArrayView<T, N>() const
    {
        const std::optional<Array> grad = GetGrad();
        GradArrayView<T, N> view = {*this, grad ? ArrayView<T, N>(*grad) : ArrayView<T, N>()};
        if (m_array.RetainsGrad())
            view.grads.data.address |= retained_grad_tag;
        return view;
    }

    operator AppendArrayView<T>() const
    {
        static_assert(N == 1, "Appendable arrays have one dimension");
        const std::optional<AnyArray> count = m_array.GetCount();
        if (!count)
            throw ArgumentError("Appending needs an appendable array, create it with a count");
        return {*this, {count->GetPtr()}, {}};
    }

    void Assign(const std::vector<T>& values, const Stream& stream) const
    {
        if (values.size() != GetSize())
            throw ArgumentError("Assigning {} values to an array of {}", values.size(), GetSize());

        m_array.Write(0, values.data(), values.size(), stream);
    }

    void Zero(const Stream& stream) const
    {
        m_array.Zero(stream);
    }

    void Fill(const T& value, const Stream& stream) const
    {
        m_array.Fill(&value, stream);
    }

    std::vector<T> List(const Stream& stream) const
    {
        std::vector<T> values(GetSize());
        m_array.Read(0, values.data(), values.size(), stream);
        return values;
    }

    T ReadItem(const Stream& stream, size_t index = 0) const
    {
        T value;
        m_array.Read(index, &value, 1, stream);
        return value;
    }

    ArrayReadback ReadAsync(const Stream& stream) const
    {
        return m_array.ReadAsync(stream);
    }

  private:
    static Shape ToShape(const std::vector<int32_t>& extents)
    {
        Shape shape = {};
        for (int axis = 0; axis < N; ++axis)
            shape[axis] = extents[axis];
        return shape;
    }

    AnyArray m_array;
};

template <typename T, int N>
std::optional<Array<int32_t>> Array<T, N>::GetCount() const
{
    const std::optional<AnyArray> count = m_array.GetCount();
    return count ? std::optional<Array<int32_t>>(Array<int32_t>(*count)) : std::nullopt;
}

template <typename T, size_t N = 1>
Array<T, static_cast<int>(N)> Empty(const std::array<int32_t, N>& shape, const Device& device)
{
    return Array<T, static_cast<int>(N)>(Empty({shape.begin(), shape.end()}, dtype_for<T>, device));
}

template <typename T, size_t N = 1>
Array<T, static_cast<int>(N)> Zeros(const std::array<int32_t, N>& shape, const Stream& stream)
{
    return Array<T, static_cast<int>(N)>(Zeros({shape.begin(), shape.end()}, dtype_for<T>, stream));
}

template <typename T, size_t N = 1>
Array<T, static_cast<int>(N)> Ones(const std::array<int32_t, N>& shape, const Stream& stream)
{
    static_assert(dtype_for<T>.kind != ElementKind::Struct, "Ones needs numeric elements");
    return Array<T, static_cast<int>(N)>(Ones({shape.begin(), shape.end()}, dtype_for<T>, stream));
}

template <typename T, size_t N = 1>
Array<T, static_cast<int>(N)> Full(
    const std::array<int32_t, N>& shape,
    const T& value,
    const Stream& stream
)
{
    return Array<T, static_cast<int>(N)>(
        Full({shape.begin(), shape.end()}, dtype_for<T>, &value, stream)
    );
}

template <typename T, int N>
Array<T, N> EmptyLike(const Array<T, N>& src)
{
    return Empty<T, N>(src.GetShape(), src.GetDevice());
}

template <typename T, int N>
Array<T, N> ZerosLike(const Array<T, N>& src, const Stream& stream)
{
    return Zeros<T, N>(src.GetShape(), stream);
}

template <typename T, int N>
Array<T, N> OnesLike(const Array<T, N>& src, const Stream& stream)
{
    return Ones<T, N>(src.GetShape(), stream);
}

template <typename T, int N>
Array<T, N> FullLike(const Array<T, N>& src, const T& value, const Stream& stream)
{
    return Full<T, N>(src.GetShape(), value, stream);
}

template <typename T, int N>
void Copy(
    const Array<T, N>& dest,
    const std::vector<T>& src,
    const Stream& stream,
    size_t dest_offset = 0,
    size_t src_offset = 0,
    const std::optional<size_t>& count = std::nullopt
)
{
    const size_t copied = count.value_or(src.size());
    RequireElementRange(src_offset, copied, src.size());

    const AnyArray& target = dest;
    target.Write(dest_offset, src.data() + src_offset, copied, stream);
}

template <typename T, int N>
void Copy(
    std::vector<T>& dest,
    const Array<T, N>& src,
    const Stream& stream,
    size_t dest_offset = 0,
    size_t src_offset = 0,
    const std::optional<size_t>& count = std::nullopt
)
{
    const size_t copied = count.value_or(src.GetSize());
    RequireElementRange(dest_offset, copied, dest.size());

    const AnyArray& source = src;
    source.Read(src_offset, dest.data() + dest_offset, copied, stream);
}

template <typename T, int N>
Array<T, N> Clone(const Array<T, N>& src, const Stream& stream)
{
    return Array<T, N>(Clone(static_cast<const AnyArray&>(src), stream));
}

}  // namespace chrono_compute
