// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <optional>

#include <nanobind/nanobind.h>
#include <nanobind/ndarray.h>
#include <nanobind/stl/vector.h>

#include "chrono_compute/python/array_casters.h"
#include "chrono_compute/python/value_casters.h"
#include "chrono_compute/runtime/array/AnyArray.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Device.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/types/DataType.h"

namespace chrono_compute::python {

struct ArrayArgument {
    nanobind::object value;
};

struct ArrayImport {
    std::optional<DataType> dtype = std::nullopt;
    std::optional<Device> device = std::nullopt;
    std::optional<Stream> stream = std::nullopt;
    std::optional<bool> copy = std::nullopt;
};

inline bool IsOnDevice(nanobind::handle value)
{
    if (nanobind::isinstance<AnyArray>(value))
        return true;
    if (!nanobind::hasattr(value, "__dlpack_device__"))
        return false;

    const nanobind::object device = value.attr("__dlpack_device__")();
    const int device_type = nanobind::cast<int>(nanobind::object(device[0]));
    return device_type != nanobind::device::cpu::value;
}

inline AnyArray ImportArray(nanobind::handle value, const ArrayImport& options = {})
{
    if (nanobind::isinstance<AnyArray>(value))
        return nanobind::cast<AnyArray>(value);
    if (!IsOnDevice(value))
        throw ArgumentError("Expected an array on a device, not host values");

    nanobind::dict arguments;
    if (options.dtype)
        arguments["dtype"] = FindDtypeClass(*options.dtype);
    if (options.device)
        arguments["device"] = nanobind::cast(*options.device);
    if (options.stream)
        arguments["stream"] = nanobind::cast(*options.stream);
    if (options.copy)
        arguments["copy"] = nanobind::cast(*options.copy);

    const nanobind::module_ package = nanobind::module_::import_("chrono_compute");
    return nanobind::cast<AnyArray>(package.attr("from_dlpack")(value, **arguments));
}

inline AnyArray LoadArray(nanobind::handle value, const DataType& dtype, const Device& device)
{
    if (IsOnDevice(value))
        return ImportArray(value, {dtype});

    const nanobind::object shape = nanobind::module_::import_("numpy").attr("shape")(value);
    const nanobind::object element_shape = nanobind::tuple(nanobind::cast(dtype.GetShape()));
    nanobind::object values = nanobind::borrow(value);
    if (shape.equal(element_shape))
        values = nanobind::make_tuple(value);

    const nanobind::object make_array = nanobind::module_::import_("chrono_compute").attr("array");
    return nanobind::cast<AnyArray>(make_array(
        values,
        nanobind::arg("dtype") = FindDtypeClass(dtype),
        nanobind::arg("device") = nanobind::cast(device)
    ));
}

}  // namespace chrono_compute::python

namespace nanobind::detail {

template <>
struct type_caster<chrono_compute::python::ArrayArgument> {
    NB_TYPE_CASTER(
        chrono_compute::python::ArrayArgument,
        const_name("chrono_compute.array | numpy.typing.ArrayLike")
    )

    bool from_python(handle source, uint32_t, cleanup_list*) noexcept
    {
        value.value = borrow(source);
        return true;
    }
};

}  // namespace nanobind::detail
