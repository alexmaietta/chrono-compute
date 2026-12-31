// SPDX-License-Identifier: BSD-3-Clause

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>
#include <optional>
#include <variant>
#include <vector>

#include "chrono_compute/runtime/array/AnyArray.h"
#include "chrono_compute/runtime/array/ArrayShape.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/module/Launch.h"

namespace chrono_compute {

namespace {

int32_t ResolvePosition(int32_t position, int32_t extent)
{
    const int32_t resolved = position < 0 ? position + extent : position;
    if (resolved < 0 || resolved >= extent)
        throw ArgumentError("The index {} is outside an axis of {}", position, extent);
    return resolved;
}

struct AxisRange {
    int32_t start;
    int32_t count;
};

int32_t ResolveBound(int32_t bound, int32_t extent)
{
    return bound < 0 ? bound + extent : bound;
}

AxisRange ResolveForwardSlice(const ArraySlice& slice, int32_t extent)
{
    const int32_t first = ResolveBound(slice.start.value_or(0), extent);
    const int32_t end = ResolveBound(slice.stop.value_or(extent), extent);
    const bool fits_in_axis = 0 <= first && first <= end && end <= extent;
    if (!fits_in_axis)
        throw ArgumentError("The slice {}:{} does not fit an axis of {}", first, end, extent);

    return {first, (end - first + slice.step - 1) / slice.step};
}

AxisRange ResolveBackwardSlice(const ArraySlice& slice, int32_t extent)
{
    const int32_t before_first_element = -1;
    const int32_t first = slice.start ? ResolveBound(*slice.start, extent) : extent - 1;
    const int32_t end = slice.stop ? ResolveBound(*slice.stop, extent) : before_first_element;
    const bool fits_in_axis = before_first_element <= end && end <= first && first < extent;
    if (!fits_in_axis)
        throw ArgumentError(
            "The backward slice {}:{} does not fit an axis of {}", first, end, extent
        );

    const int32_t stride = -slice.step;
    const int32_t count = (first - end + stride - 1) / stride;
    return {count == 0 ? 0 : first, count};
}

AxisRange ResolveSlice(const ArraySlice& slice, int32_t extent)
{
    if (slice.step == 0)
        throw ArgumentError("Slices need a nonzero step");

    if (slice.step > 0)
        return ResolveForwardSlice(slice, extent);
    return ResolveBackwardSlice(slice, extent);
}

int32_t ScaleStride(int32_t stride, int32_t step)
{
    const int64_t scaled = int64_t{stride} * step;
    const bool fits_in_stride = std::numeric_limits<int32_t>::min() <= scaled &&
                                scaled <= std::numeric_limits<int32_t>::max();
    if (!fits_in_stride)
        throw ArgumentError("A slice step of {} overflows the byte stride {}", step, stride);
    return static_cast<int32_t>(scaled);
}

void RequirePermutation(const std::vector<int32_t>& axes, size_t dimension_count)
{
    std::vector<int32_t> sorted = axes;
    std::sort(sorted.begin(), sorted.end());

    bool is_permutation = sorted.size() == dimension_count;
    for (size_t axis = 0; is_permutation && axis < sorted.size(); ++axis)
        is_permutation = sorted[axis] == static_cast<int32_t>(axis);
    if (!is_permutation)
        throw ArgumentError(
            "Transposing an array of {} dimensions needs a permutation of its axes", dimension_count
        );
}

std::vector<int32_t> InferShape(std::vector<int32_t> shape, size_t size)
{
    const auto inferred = std::find(shape.begin(), shape.end(), -1);
    const bool infers_twice =
        inferred != shape.end() && std::find(inferred + 1, shape.end(), -1) != shape.end();
    if (infers_twice)
        throw ArgumentError("A shape infers at most one extent marked -1");

    if (inferred != shape.end())
    {
        *inferred = 1;
        const size_t known = CountElements(shape);
        *inferred = known == 0 ? 0 : static_cast<int32_t>(size / known);
    }

    const size_t reshaped = CountElements(shape);
    if (reshaped != size)
        throw ArgumentError("{} elements cannot be reshaped into {}", size, reshaped);
    return shape;
}

std::optional<std::vector<int32_t>> FindReshapedStrides(
    const AnyArray& array,
    const std::vector<int32_t>& reshaped
)
{
    const std::vector<int32_t>& shape = array.GetShape();
    const std::vector<int32_t>& strides = array.GetStrides();
    std::vector<int32_t> found(reshaped.size());
    size_t open_axes = reshaped.size();
    int64_t run_length = 1;
    int64_t run_stride = strides.back();
    for (size_t axis = shape.size(); axis-- > 0;)
    {
        run_length *= shape[axis];
        const bool continues_run =
            axis > 0 && (shape[axis - 1] == 1 || strides[axis - 1] == run_length * run_stride);
        if (continues_run)
            continue;

        int64_t covered = 1;
        while (open_axes > 0 && (covered < run_length || reshaped[open_axes - 1] == 1))
        {
            --open_axes;
            found[open_axes] = static_cast<int32_t>(covered * run_stride);
            covered *= reshaped[open_axes];
        }
        if (covered != run_length)
            return std::nullopt;

        run_length = 1;
        run_stride = axis > 0 ? strides[axis - 1] : 0;
    }
    return found;
}

bool IsComponentType(const DataType& scalar, const DataType& composite)
{
    const size_t component_size = DataType{composite.scalar_type}.GetSize();
    return scalar.kind == ElementKind::Scalar && composite.kind != ElementKind::Struct &&
           scalar.GetSize() == component_size;
}

std::vector<int32_t> Join(const std::vector<int32_t>& first, const std::vector<int32_t>& second)
{
    std::vector<int32_t> joined = first;
    joined.insert(joined.end(), second.begin(), second.end());
    return joined;
}

struct AxisSplit {
    std::vector<int32_t> leading;
    std::vector<int32_t> trailing;
};

AxisSplit SplitAxes(const std::vector<int32_t>& extents, size_t trailing_count)
{
    const size_t leading_count = extents.size() - std::min(trailing_count, extents.size());
    const auto boundary = extents.begin() + static_cast<std::ptrdiff_t>(leading_count);
    return {{extents.begin(), boundary}, {boundary, extents.end()}};
}

AnyArray SplitComponents(const AnyArray& array, const DataType& scalar)
{
    const std::vector<int32_t> components = array.GetDtype().GetShape();
    const std::vector<int32_t> component_strides =
        DescribeContiguousStrides(components, scalar.GetSize());

    return AnyArray(
        array.GetBuffer(),
        scalar,
        Join(array.GetShape(), components),
        Join(array.GetStrides(), component_strides),
        array.GetOffset()
    );
}

AnyArray JoinComponents(const AnyArray& array, const DataType& composite)
{
    const std::vector<int32_t> components = composite.GetShape();
    const AxisSplit shape = SplitAxes(array.GetShape(), components.size());
    const AxisSplit strides = SplitAxes(array.GetStrides(), components.size());

    const std::vector<int32_t> component_strides =
        DescribeContiguousStrides(components, array.GetDtype().GetSize());
    const bool ends_in_components =
        shape.trailing == components && strides.trailing == component_strides;
    if (!ends_in_components)
        throw ArgumentError(
            "Viewing as {} needs the last axes to hold contiguous components", composite.GetName()
        );

    if (shape.leading.empty())
        return AnyArray(array.GetBuffer(), composite, {1}, {}, array.GetOffset());
    return AnyArray(
        array.GetBuffer(), composite, shape.leading, strides.leading, array.GetOffset()
    );
}

template <typename MakeView>
AnyArray KeepGradAndResources(
    const AnyArray& view,
    const AnyArray& source,
    const MakeView& make_view
)
{
    const AnyArray holding = view.WithHeldResources(source.GetHeldResources());
    const std::optional<AnyArray> grad = source.GetGrad();
    if (!grad)
        return holding;

    const AnyArray tracked = holding.WithGrad(make_view(*grad));
    return source.RetainsGrad() ? tracked.WithRetainedGrad() : tracked;
}

}  // namespace

AnyArray AnyArray::operator[](const std::vector<ArrayIndex>& indices) const
{
    if (indices.size() > m_shape.size())
        throw ArgumentError(
            "Indexing an array of {} dimensions with {} indices", m_shape.size(), indices.size()
        );

    const bool picks_one_element =
        indices.size() == m_shape.size() &&
        std::all_of(indices.begin(), indices.end(), [](const ArrayIndex& index) {
            return std::holds_alternative<int32_t>(index);
        });
    if (picks_one_element)
        throw ArgumentError("Arrays have no item indexing, slice at least one axis");

    std::vector<int32_t> shape;
    std::vector<int32_t> strides;
    int64_t offset = static_cast<int64_t>(m_offset);
    for (size_t axis = 0; axis < m_shape.size(); ++axis)
    {
        const ArrayIndex index = axis < indices.size() ? indices[axis] : ArrayIndex{ArraySlice{}};
        const int64_t stride = m_strides[axis];

        if (const int32_t* position = std::get_if<int32_t>(&index))
        {
            offset += stride * ResolvePosition(*position, m_shape[axis]);
            continue;
        }

        const ArraySlice& slice = std::get<ArraySlice>(index);
        const AxisRange range = ResolveSlice(slice, m_shape[axis]);
        if (range.count > 0)
            offset += stride * range.start;
        shape.push_back(range.count);
        strides.push_back(ScaleStride(m_strides[axis], slice.step));
    }

    const AnyArray view(m_buffer, m_dtype, shape, strides, static_cast<size_t>(offset));
    return KeepGradAndResources(view, *this, [&](const AnyArray& grad) { return grad[indices]; });
}

AnyArray AnyArray::Transpose(const std::optional<std::vector<int32_t>>& axes) const
{
    std::vector<int32_t> order(m_shape.size());
    for (size_t axis = 0; axis < order.size(); ++axis)
        order[axis] = static_cast<int32_t>(order.size() - 1 - axis);
    if (axes)
    {
        RequirePermutation(*axes, m_shape.size());
        order = *axes;
    }

    std::vector<int32_t> shape;
    std::vector<int32_t> strides;
    for (int32_t axis : order)
    {
        shape.push_back(m_shape[axis]);
        strides.push_back(m_strides[axis]);
    }

    const AnyArray view(m_buffer, m_dtype, shape, strides, m_offset);
    return KeepGradAndResources(view, *this, [&](const AnyArray& grad) {
        return grad.Transpose(axes);
    });
}

AnyArray AnyArray::Reshape(const std::vector<int32_t>& shape) const
{
    const std::vector<int32_t> reshaped = InferShape(shape, GetSize());
    const bool packs_elements = IsContiguous() || GetSize() == 0;
    const std::optional<std::vector<int32_t>> strides =
        packs_elements ? std::vector<int32_t>() : FindReshapedStrides(*this, reshaped);
    if (!strides)
        throw ArgumentError(
            "Reshaping can't merge axes that aren't contiguous with each other, make a contiguous "
            "copy first"
        );

    const AnyArray view(m_buffer, m_dtype, reshaped, *strides, m_offset);
    return KeepGradAndResources(view, *this, [&](const AnyArray& grad) {
        return grad.Reshape(shape);
    });
}

AnyArray AnyArray::Flatten() const
{
    if (m_shape.size() == 1)
        return *this;

    return Reshape({-1});
}

AnyArray AnyArray::View(const DataType& dtype) const
{
    const bool keeps_grad = dtype.IsDifferentiable() && dtype.scalar_type == m_dtype.scalar_type;
    if (keeps_grad && RequiresGrad())
        return KeepGradAndResources(Detach().View(dtype), *this, [&](const AnyArray& grad) {
            return grad.View(dtype);
        });

    if (dtype.GetSize() == m_dtype.GetSize())
        return AnyArray(m_buffer, dtype, m_shape, m_strides, m_offset)
            .WithHeldResources(GetHeldResources());

    if (IsComponentType(dtype, m_dtype))
        return SplitComponents(*this, dtype);
    if (IsComponentType(m_dtype, dtype))
        return JoinComponents(*this, dtype);

    throw ArgumentError(
        "An array of {} cannot be viewed as {}", m_dtype.GetName(), dtype.GetName()
    );
}

}  // namespace chrono_compute
