// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/image/Pixels.h"

#include "chrono_compute/runtime/utils/Cast.h"

namespace chrono_compute::image {

namespace {

bool IsFloat(const AnyArray& array)
{
    const ScalarType type = array.GetDtype().scalar_type;
    return type == ScalarType::Float16 || type == ScalarType::Float32 ||
           type == ScalarType::Float64;
}

}  // namespace

AnyArray JoinChannels(const AnyArray& image)
{
    const DataType& dtype = image.GetDtype();
    const bool has_channel_axis = dtype.kind == ElementKind::Scalar;
    const bool has_vectors = dtype.kind == ElementKind::Vector;

    const int32_t channel_count = has_channel_axis ? image.GetShape().back() : dtype.rows;
    const bool has_color_channels = channel_count == 3 || channel_count == 4;
    if (!has_color_channels || !(has_channel_axis || has_vectors))
        throw ArgumentError("An image has 3 or 4 channels, in vectors or its last dimension");

    if (has_vectors)
        return image;
    return image.View({dtype.scalar_type, ElementKind::Vector, channel_count});
}

void RequireFloats(const AnyArray& values, const char* name)
{
    if (!IsFloat(values))
        throw ArgumentError("{} are floats, not {}", name, values.GetDtype().GetName());
}

AnyArray PrepareValues(const AnyArray& values, const DataType& dtype, const Stream& stream)
{
    RequireSameDevice(stream.GetDevice(), values.GetDevice());

    const DataType& source_dtype = values.GetDtype();
    if (source_dtype.kind != ElementKind::Scalar)
        throw ArgumentError("Pixels hold single numbers here, not {}", source_dtype.GetName());
    if (source_dtype == dtype)
        return values.Contiguous(stream);

    const AnyArray converted = Empty(values.GetShape(), dtype, stream.GetDevice());
    utils::ArrayCast(values, converted, stream);
    return converted;
}

AnyArray PrepareIds(const AnyArray& ids, const DataType& dtype, const Stream& stream)
{
    if (IsFloat(ids))
        throw ArgumentError("Ids are integers, not {}", ids.GetDtype().GetName());
    return PrepareValues(ids, dtype, stream);
}

void FinishOutput(const AnyArray& out, const AnyArray& colors, const Stream& stream)
{
    if (!out.IsContiguous())
        Copy(JoinChannels(out), colors, stream);
}

}  // namespace chrono_compute::image
