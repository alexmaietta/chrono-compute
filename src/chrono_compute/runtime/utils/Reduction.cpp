// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/utils/Reduction.h"

#include <cstddef>

#include "chrono_compute/runtime/core/Error.h"

namespace chrono_compute::utils {

namespace {

std::optional<int32_t> ResolveAxis(std::optional<int32_t> axis, size_t dimension_count)
{
    if (!axis)
        return std::nullopt;

    const int32_t dimensions = static_cast<int32_t>(dimension_count);
    const int32_t resolved = *axis < 0 ? *axis + dimensions : *axis;
    if (resolved < 0 || resolved >= dimensions)
        throw ArgumentError("The axis {} is outside an array of {} dimensions", *axis, dimensions);
    return resolved;
}

}  // namespace

std::vector<int32_t> DescribeReducedShape(const AnyArray& values, std::optional<int32_t> axis)
{
    const std::optional<int32_t> resolved = ResolveAxis(axis, values.GetShape().size());
    if (!resolved)
        return {1};

    std::vector<int32_t> shape = values.GetShape();
    shape[*resolved] = 1;
    return shape;
}

ReducedItems ResolveItems(const AnyArray& values, std::optional<int32_t> axis)
{
    const std::optional<int32_t> resolved = ResolveAxis(axis, values.GetShape().size());
    const int32_t extent =
        resolved ? values.GetShape()[*resolved] : static_cast<int32_t>(values.GetSize());
    return {resolved, extent};
}

Reduction DescribeReduction(const AnyArray& values, const ReducedItems& items, const Stream& stream)
{
    const AnyArray plain = values.Detach();
    const AnyArray reduced = items.axis ? plain : plain.Contiguous(stream).Flatten();
    return {reduced, items.axis.value_or(0), items.count};
}

void RequireOutput(const AnyArray& out, const DataType& dtype, const std::vector<int32_t>& shape)
{
    if (out.GetDtype() != dtype || out.GetShape() != shape)
        throw ArgumentError("A reduction writes {} elements of the reduced shape", dtype.GetName());
}

LaneLayout DescribeSingleLane(uint64_t address)
{
    LaneLayout layout = {};
    layout.address = address;
    std::fill(std::begin(layout.outer_shape), std::end(layout.outer_shape), 1);
    layout.component_count = 1;
    return layout;
}

LaneLayout DescribeLanes(const Reduction& reduction)
{
    const AnyArray& values = reduction.values;
    const DataType& dtype = values.GetDtype();

    LaneLayout layout = DescribeSingleLane(values.GetPtr());
    layout.component_count = dtype.GetComponentCount();
    layout.component_stride = static_cast<int32_t>(DataType{dtype.scalar_type}.GetSize());
    layout.item_count = reduction.count;
    layout.item_stride = values.GetStrides()[reduction.axis];

    int32_t outer = reduction_outer_dimension_count;
    for (int32_t axis = static_cast<int32_t>(values.GetShape().size()) - 1; axis >= 0; --axis)
    {
        if (axis == reduction.axis)
            continue;

        --outer;
        layout.outer_shape[outer] = values.GetShape()[axis];
        layout.outer_strides[outer] = values.GetStrides()[axis];
    }
    return layout;
}

int32_t CountOuter(const LaneLayout& layout)
{
    int32_t count = 1;
    for (int32_t extent : layout.outer_shape)
        count *= extent;
    return count;
}

int32_t CountTiles(int32_t item_count)
{
    return std::max((item_count + reduction_tile_size - 1) / reduction_tile_size, 1);
}

}  // namespace chrono_compute::utils
