// SPDX-License-Identifier: BSD-3-Clause

#include <cstdint>
#include <cstring>
#include <optional>
#include <string>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/string.h>

#include "bindings.h"
#include "chrono_compute/runtime/types/DataType.h"
#include "values/values.h"

namespace nb = nanobind;
using namespace nb::literals;

namespace chrono_compute::python {

namespace {

bool IsFloat(ScalarType type)
{
    return type == ScalarType::Float16 || type == ScalarType::BFloat16 ||
           type == ScalarType::Float32 || type == ScalarType::Float64;
}

struct ComponentRange {
    const char* name;
    int32_t offset;
    int32_t length;
    std::optional<DataType> dtype;
};

std::vector<ComponentRange> ListComponentRanges(const DataType& dtype)
{
    constexpr int32_t named_axes = 4;
    const bool has_axes =
        (dtype.kind == ElementKind::Vector || dtype.kind == ElementKind::Quaternion) &&
        dtype.rows <= named_axes;
    if (has_axes)
    {
        const char* axes[named_axes] = {"x", "y", "z", "w"};
        std::vector<ComponentRange> ranges;
        for (int32_t axis = 0; axis < dtype.rows; ++axis)
            ranges.push_back({axes[axis], axis, 1, std::nullopt});
        return ranges;
    }

    if (dtype.kind == ElementKind::Transform)
    {
        constexpr int32_t position_length = 3;
        constexpr int32_t rotation_length = 4;
        const DataType position = DescribeVector(position_length, dtype.scalar_type);
        const DataType rotation = {dtype.scalar_type, ElementKind::Quaternion, rotation_length};
        return {
            {"p", 0, position_length, position}, {"q", position_length, rotation_length, rotation}
        };
    }

    return {};
}

std::string NameComponentType(const DataType& dtype, const ComponentRange& range, nb::handle types)
{
    if (range.dtype)
        return nb::cast<std::string>(types.attr("__name__")) + "." + range.dtype->GetName();
    return IsFloat(dtype.scalar_type) ? "float" : "int";
}

nb::object MakeComponentProperty(
    const DataType& dtype,
    const ComponentRange& range,
    nb::handle types
)
{
    const std::string name = range.name;
    const std::string type = NameComponentType(dtype, range, types);
    const std::string getter_signature = "def " + name + "(self) -> " + type;
    const std::string setter_signature = "def " + name + "(self, value: " + type + ", /) -> None";

    const nb::object getter = nb::cpp_function(
        [range](nb::handle self) -> nb::object {
            const nb::object components = ToArray(self).attr("ravel")().attr("tolist")();
            if (!range.dtype)
                return components[nb::int_(range.offset)];

            const nb::slice span(range.offset, range.offset + range.length, 1);
            return FindDtypeClass(*range.dtype)(components[span]);
        },
        nb::is_method(),
        nb::sig(getter_signature.c_str())
    );

    const nb::object setter = nb::cpp_function(
        [range](nb::handle self, nb::handle source) {
            const ComponentSpan span = {
                NameClass(self) + "." + range.name, range.offset, range.length
            };
            WriteComponents(
                nb::cast<Value&>(self), self, span, FlattenComponents(nb::make_tuple(source))
            );
        },
        nb::is_method(),
        nb::sig(setter_signature.c_str())
    );

    return nb::module_::import_("builtins").attr("property")(getter, setter);
}

const char* NameBase(const DataType& dtype)
{
    const bool is_float = IsFloat(dtype.scalar_type);
    switch (dtype.kind)
    {
    case ElementKind::Matrix:
        return "FloatMatrix";
    case ElementKind::Quaternion:
        return "FloatQuaternion";
    case ElementKind::Transform:
        return "FloatTransform";
    case ElementKind::Vector:
        return is_float ? "FloatVector" : "IntVector";
    default:
        break;
    }

    if (dtype.scalar_type == ScalarType::Bool)
        return "BoolScalar";
    return is_float ? "FloatScalar" : "IntScalar";
}

struct ValueModules {
    nb::handle types;
    nb::handle values;
};

nb::object MakeValueClass(
    const DataType& dtype,
    const std::string& name,
    const ValueModules& modules
)
{
    nb::dict members;
    members["__module__"] = modules.types.attr("__name__");
    members["dtype"] = dtype;
    for (const ComponentRange& range : ListComponentRanges(dtype))
        members[range.name] = MakeComponentProperty(dtype, range, modules.types);

    const nb::handle root = modules.values.attr("ValueType");
    const nb::handle metaclass = reinterpret_cast<PyObject*>(Py_TYPE(root.ptr()));
    const nb::tuple bases = nb::make_tuple(modules.values.attr(NameBase(dtype)));
    return metaclass(name, bases, members);
}

nb::type_object FindClass(const DataType& dtype)
{
    if (const std::optional<nb::type_object> texture = FindTextureClass(dtype))
        return *texture;
    if (dtype.kind == ElementKind::Struct)
    {
        const nb::module_ structs = nb::module_::import_("chrono_compute._structs");
        return nb::borrow<nb::type_object>(structs.attr("find_class")(dtype));
    }

    const nb::module_ types = nb::module_::import_("chrono_compute._chrono_compute._types");
    const nb::dict classes = nb::borrow<nb::dict>(types.attr("_classes"));
    const nb::object key = nb::cast(dtype);
    if (!classes.contains(key))
    {
        const nb::module_ values = nb::module_::import_("chrono_compute._chrono_compute._values");
        classes[key] = MakeValueClass(dtype, dtype.GetName(), {types, values});
    }
    return nb::borrow<nb::type_object>(classes[key]);
}

}  // namespace

void BindValueClasses(nb::module_& types, nb::handle values)
{
    nb::dict classes;
    types.attr("_classes") = classes;

    for (const NamedDataType& named : named_dtypes)
    {
        const nb::object dtype = nb::cast(named.dtype);
        if (!classes.contains(dtype))
            classes[dtype] = MakeValueClass(named.dtype, named.name, {types, values});
        types.attr(named.name) = classes[dtype];
    }

    types.def("_find_class", &FindClass, "dtype"_a);
}

nb::list ListValues(nb::handle elements, const DataType& dtype)
{
    const nb::type_object value_class = FindDtypeClass(dtype);
    const nb::bytes bytes = nb::borrow<nb::bytes>(elements.attr("tobytes")());
    const size_t size = dtype.GetSize();

    nb::list values;
    for (size_t offset = 0; offset < bytes.size(); offset += size)
    {
        nb::object value = value_class();
        std::memcpy(nb::cast<Value&>(value).bytes.data(), bytes.c_str() + offset, size);
        values.append(value);
    }
    return values;
}

}  // namespace chrono_compute::python
