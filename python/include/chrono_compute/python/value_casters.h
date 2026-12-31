// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <cstdint>
#include <cstring>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include <nanobind/nanobind.h>

#include "chrono_compute/runtime/types/DataType.h"

namespace chrono_compute::python {

struct Value {
    std::vector<std::byte> bytes;
    std::string field_name;
};

struct ColorArgument : Vec4 {};

template <typename Element>
inline constexpr std::string_view value_class_name = FindLayoutName(dtype_for<Element>);

inline nanobind::type_object FindDtypeClass(const DataType& dtype)
{
    const nanobind::module_ types =
        nanobind::module_::import_("chrono_compute._chrono_compute._types");
    return nanobind::borrow<nanobind::type_object>(types.attr("_find_class")(dtype));
}

}  // namespace chrono_compute::python

namespace nanobind::detail {

template <typename Element, size_t... Index>
constexpr auto DescribeValueClass(std::index_sequence<Index...>)
{
    constexpr std::string_view name = chrono_compute::python::value_class_name<Element>;
    return const_name("chrono_compute.") + descr<sizeof...(Index)>(name[Index]...);
}

template <typename Element>
struct ValueCaster {
    static constexpr std::string_view class_name =
        chrono_compute::python::value_class_name<Element>;
    static_assert(!class_name.empty(), "Only named value types have a class");

    static constexpr auto value_class =
        DescribeValueClass<Element>(std::make_index_sequence<class_name.size()>());

    NB_TYPE_CASTER(
        Element,
        const_name('@') + value_class + const_name(" | numpy.typing.ArrayLike@") + value_class +
            const_name('@')
    )

    bool from_python(handle source, uint32_t flags, cleanup_list*) noexcept
    {
        try
        {
            const type_object element_class =
                chrono_compute::python::FindDtypeClass(chrono_compute::dtype_for<Element>);
            const bool is_element = PyObject_IsInstance(source.ptr(), element_class.ptr()) == 1;
            const bool may_convert = flags & uint32_t(cast_flags::convert);
            if (!is_element && !may_convert)
                return false;

            const object element = is_element ? borrow(source) : element_class(source);
            const auto& stored = cast<const chrono_compute::python::Value&>(element);
            std::memcpy(&value, stored.bytes.data(), sizeof(Element));
            return true;
        }
        catch (const python_error&)
        {
            return false;
        }
    }

    static handle from_cpp(const Element& element, rv_policy, cleanup_list*) noexcept
    {
        try
        {
            object result =
                chrono_compute::python::FindDtypeClass(chrono_compute::dtype_for<Element>)();
            auto& stored = cast<chrono_compute::python::Value&>(result);
            std::memcpy(stored.bytes.data(), &element, sizeof(Element));
            return result.release();
        }
        catch (python_error& error)
        {
            error.restore();
            return {};
        }
    }
};

template <typename T, int N>
struct type_caster<chrono_compute::Vector<T, N>> : ValueCaster<chrono_compute::Vector<T, N>> {};

template <typename T, int R, int C>
struct type_caster<chrono_compute::Matrix<T, R, C>> : ValueCaster<chrono_compute::Matrix<T, R, C>> {
};

template <typename T>
struct type_caster<chrono_compute::Quaternion<T>> : ValueCaster<chrono_compute::Quaternion<T>> {};

template <typename T>
struct type_caster<chrono_compute::Transformation<T>>
    : ValueCaster<chrono_compute::Transformation<T>> {};

template <>
struct type_caster<chrono_compute::python::ColorArgument> {
    NB_TYPE_CASTER(
        chrono_compute::python::ColorArgument,
        const_name("chrono_compute.vec4 | chrono_compute.vec3 | numpy.typing.ArrayLike")
    )

    bool from_python(handle source, uint32_t, cleanup_list*) noexcept
    {
        chrono_compute::Vec4 color;
        if (try_cast(source, color))
        {
            value = {color};
            return true;
        }

        chrono_compute::Vec3 opaque;
        if (!try_cast(source, opaque))
            return false;
        value = {{opaque.x, opaque.y, opaque.z, 1.0f}};
        return true;
    }
};

}  // namespace nanobind::detail
