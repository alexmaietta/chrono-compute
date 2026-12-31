// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/utils/Cast.h"

#include <algorithm>
#include <array>
#include <limits>
#include <type_traits>

#include "Cast_kernels.h"
#include "chrono_compute/runtime/array/tape/TapeRecording.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/TypedKernel.h"

namespace chrono_compute::utils {

namespace {

struct CastOperands {
    AnyArray source;
    AnyArray target;
};

void RequireNumericElements(const AnyArray& array)
{
    if (array.GetDtype().kind == ElementKind::Struct)
        throw ArgumentError(
            "Casting needs numeric elements, not a struct of {} bytes", array.GetDtype().GetSize()
        );
}

bool HasMatchingLayout(const AnyArray& a, const AnyArray& b)
{
    return a.GetShape().size() == b.GetShape().size() &&
           a.GetDtype().GetShape() == b.GetDtype().GetShape();
}

AnyArray FlattenScalars(const AnyArray& array)
{
    const DataType scalar = {array.GetDtype().scalar_type};
    return array.Flatten().View(scalar).Flatten();
}

AnyArray TakeLeading(const AnyArray& array, int32_t count)
{
    if (array.GetShape().size() != 1)
        throw ArgumentError(
            "Casting part of an array needs one dimension, not {}", array.GetShape().size()
        );
    if (count < 0 || count > array.GetShape()[0])
        throw ArgumentError(
            "Cannot cast {} elements of an array of {}", count, array.GetShape()[0]
        );

    return array[{ArraySlice{0, count}}];
}

CastOperands MatchOperands(
    const AnyArray& source,
    const AnyArray& target,
    std::optional<int32_t> count
)
{
    if (!HasMatchingLayout(source, target))
    {
        const AnyArray source_scalars = FlattenScalars(source);
        const AnyArray target_scalars = FlattenScalars(target);
        if (!count)
            return MatchOperands(source_scalars, target_scalars, std::nullopt);
        return MatchOperands(
            source_scalars, target_scalars, *count * source.GetDtype().GetComponentCount()
        );
    }

    if (count)
        return {TakeLeading(source, *count), TakeLeading(target, *count)};

    if (source.GetShape() != target.GetShape())
        throw ArgumentError("Casting needs a source and target of one shape");
    return {source, target};
}

int32_t ClassifyScalar(ScalarType type)
{
    return VisitScalarType(type, [](auto scalar) {
        using Scalar = decltype(scalar);
        if constexpr (std::is_same_v<Scalar, Bool>)
            return cast_bool;
        else if constexpr (std::is_same_v<Scalar, BFloat16>)
            return cast_bfloat16;
        else if constexpr (std::is_same_v<Scalar, Half> || std::is_floating_point_v<Scalar>)
            return cast_float;
        else if constexpr (std::is_signed_v<Scalar>)
            return cast_signed;
        else
            return cast_unsigned;
    });
}

CastLayout DescribeCastLayout(const AnyArray& array)
{
    const DataType scalar = {array.GetDtype().scalar_type};
    return {
        DescribeElements(array),
        static_cast<int32_t>(scalar.GetSize()),
        ClassifyScalar(scalar.scalar_type)
    };
}

bool HoldsDoubles(const AnyArray& array)
{
    return array.GetDtype().scalar_type == ScalarType::Float64;
}

template <typename Parameters>
void LaunchCast(
    const TypedKernel<Parameters>& kernel,
    const CastOperands& operands,
    const Stream& stream
)
{
    const int32_t component_count = operands.source.GetDtype().GetComponentCount();
    const size_t item_count = operands.source.GetSize() * static_cast<size_t>(component_count);
    if (item_count > static_cast<size_t>(std::numeric_limits<int32_t>::max()))
        throw ArgumentError("Casting {} components exceeds the kernel item limit", item_count);

    const int32_t items = static_cast<int32_t>(item_count);
    const int32_t block_size = static_cast<int32_t>(kernel.code.block_shape[0]);
    const int32_t thread_count =
        std::min(items, static_cast<int32_t>(portable_group_count) * block_size);

    const LaunchSize threads = thread_count;
    Launch(
        kernel,
        threads,
        {DescribeCastLayout(operands.source),
         DescribeCastLayout(operands.target),
         component_count,
         items,
         thread_count},
        stream
    );
}

}  // namespace

void ArrayCast(
    const AnyArray& source,
    const AnyArray& target,
    const Stream& stream,
    std::optional<int32_t> count
)
{
    RequireSameDevice(stream.GetDevice(), source.GetDevice());
    RequireSameDevice(stream.GetDevice(), target.GetDevice());
    RefuseGradients("casts", {source, target});
    RequireNumericElements(source);
    RequireNumericElements(target);

    const CastOperands operands = MatchOperands(source, target, count);
    if (operands.source.GetSize() == 0)
        return;

    if (operands.source.GetDtype() == operands.target.GetDtype())
        Copy(operands.target, operands.source, stream);
    else if (HoldsDoubles(operands.source) || HoldsDoubles(operands.target))
        LaunchCast(CastDoubles, operands, stream);
    else
        LaunchCast(CastScalars, operands, stream);
}

}  // namespace chrono_compute::utils
