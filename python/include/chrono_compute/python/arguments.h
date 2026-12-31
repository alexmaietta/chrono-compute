// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include "chrono_compute/runtime/array/AnyArray.h"
#include "chrono_compute/runtime/device/Device.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/types/DataType.h"

namespace chrono_compute::python {

template <typename Type, typename Source>
struct ConvertibleArgument : Type {};

using DeviceArgument = ConvertibleArgument<Device, std::string>;
using DtypeArgument = ConvertibleArgument<DataType, nanobind::type_object>;

inline Device ChooseDevice(
    const std::optional<Device>& device,
    const std::optional<Stream>& stream = std::nullopt
)
{
    if (device)
        return *device;
    if (stream)
        return stream->GetDevice();
    return GetDevice();
}

inline Stream ChooseStream(const std::optional<Stream>& stream, const Device& device)
{
    if (!stream)
        return device.GetStream();
    RequireSameDevice(device, stream->GetDevice());
    return *stream;
}

inline Stream ChooseStream(const std::optional<Stream>& stream)
{
    return stream ? *stream : GetDevice().GetStream();
}

inline Stream ChooseStream(const std::optional<Stream>& stream, const std::vector<AnyArray>& arrays)
{
    return arrays.empty() ? ChooseStream(stream) : ChooseStream(stream, arrays.front().GetDevice());
}

}  // namespace chrono_compute::python

namespace nanobind::detail {

template <typename Type, typename Source>
struct type_caster<chrono_compute::python::ConvertibleArgument<Type, Source>> {
    using Value = chrono_compute::python::ConvertibleArgument<Type, Source>;
    static constexpr auto Name = const_name<Type>() + const_name(" | ") + make_caster<Source>::Name;
    template <typename T>
    using Cast = movable_cast_t<T>;
    template <typename T>
    static constexpr bool can_cast()
    {
        return true;
    }

    bool from_python(handle source, uint32_t flags, cleanup_list* cleanup) noexcept
    {
        make_caster<Type> caster;
        if (!caster.from_python(source, flags, cleanup))
            return false;
        value.emplace(Value{caster.operator Type&()});
        return true;
    }

    explicit operator Value*()
    {
        return &*value;
    }
    explicit operator Value&()
    {
        return *value;
    }
    explicit operator Value&&()
    {
        return std::move(*value);
    }

    std::optional<Value> value;
};

}  // namespace nanobind::detail
