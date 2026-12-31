// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <limits>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/TypedKernel.h"

namespace chrono_compute::image {

constexpr size_t threads_per_group = 256;
constexpr size_t largest_thread_count = portable_group_count * threads_per_group;

AnyArray JoinChannels(const AnyArray& image);

void RequireFloats(const AnyArray& values, const char* name);
AnyArray PrepareValues(const AnyArray& values, const DataType& dtype, const Stream& stream);
AnyArray PrepareIds(const AnyArray& ids, const DataType& dtype, const Stream& stream);

template <typename Color>
AnyArray PrepareOutput(const AnyArray& out, const AnyArray& source, const Stream& stream)
{
    RequireSameDevice(stream.GetDevice(), out.GetDevice());

    const AnyArray colors = JoinChannels(out);
    const DataType& dtype = dtype_for<Color>;
    if (colors.GetDtype() != dtype || colors.GetShape() != source.GetShape())
        throw ArgumentError("The output needs one {} pixel for every input pixel", dtype.GetName());

    return colors.IsContiguous() ? colors : EmptyLike(colors);
}

void FinishOutput(const AnyArray& out, const AnyArray& colors, const Stream& stream);

template <typename Parameters>
void LaunchPixels(
    const TypedKernel<Parameters>& kernel,
    Parameters parameters,
    size_t pixel_count,
    const Stream& stream,
    size_t thread_limit = largest_thread_count
)
{
    constexpr size_t pixel_limit = std::numeric_limits<int32_t>::max() - largest_thread_count;
    if (pixel_count > pixel_limit)
        throw ArgumentError("Converting {} pixels exceeds the kernel item limit", pixel_count);
    if (pixel_count == 0)
        return;

    const auto thread_count = static_cast<uint32_t>(std::min(pixel_count, thread_limit));
    parameters.thread_count = static_cast<int32_t>(thread_count);
    Launch(kernel, {thread_count, 1, 1}, parameters, stream);
}

}  // namespace chrono_compute::image
