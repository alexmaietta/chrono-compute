// SPDX-License-Identifier: BSD-3-Clause

#include <array>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <utility>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/operators.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/vector.h>

#include "array/host_values.h"
#include "bindings.h"
#include "chrono_compute/runtime/texture/Texture.h"
#include "chrono_compute/runtime/types/DataType.h"
#include "chrono_compute/runtime/types/KernelParameter.h"

namespace nb = nanobind;
using namespace nb::literals;

namespace chrono_compute::python {

namespace {

struct TextureView {
    nb::handle texture;
    DataType view;
};

std::array<TextureView, 4> ListTextureViews()
{
    return {{
        {nb::type<Texture1D>(), dtype_for<Texture1DView>},
        {nb::type<Texture2D>(), dtype_for<Texture2DView>},
        {nb::type<Texture3D>(), dtype_for<Texture3DView>},
        {nb::type<TextureCube>(), dtype_for<TextureCubeView>},
    }};
}

std::optional<DataType> FindTextureViewDtype(const nb::type_object& type)
{
    for (const TextureView& texture_view : ListTextureViews())
    {
        if (type.is(texture_view.texture))
            return texture_view.view;
    }
    return std::nullopt;
}

DataType DescribeType(const nb::type_object& type)
{
    if (const std::optional<DataType> dtype = FindDtypeAttribute(type))
        return *dtype;
    if (const std::optional<DataType> view = FindTextureViewDtype(type))
        return *view;

    if (type.is(reinterpret_cast<PyObject*>(&PyBool_Type)))
        return dtype_for<bool>;
    if (type.is(reinterpret_cast<PyObject*>(&PyLong_Type)))
        return dtype_for<int32_t>;
    if (type.is(reinterpret_cast<PyObject*>(&PyFloat_Type)))
        return dtype_for<float>;

    throw nb::type_error(
        ("Only bool, int, float, value, struct and texture classes stand in for a dtype, "
         "not " +
         nb::cast<std::string>(type.attr("__name__")))
            .c_str()
    );
}

void BindDataTypes(nb::module_& module)
{
    nb::enum_<ScalarType>(module, "ScalarType")
        .value("BOOL", ScalarType::Bool)
        .value("INT8", ScalarType::Int8)
        .value("UINT8", ScalarType::UInt8)
        .value("INT16", ScalarType::Int16)
        .value("UINT16", ScalarType::UInt16)
        .value("INT32", ScalarType::Int32)
        .value("UINT32", ScalarType::UInt32)
        .value("INT64", ScalarType::Int64)
        .value("UINT64", ScalarType::UInt64)
        .value("FLOAT16", ScalarType::Float16)
        .value("BFLOAT16", ScalarType::BFloat16)
        .value("FLOAT32", ScalarType::Float32)
        .value("FLOAT64", ScalarType::Float64);

    nb::enum_<ElementKind>(module, "ElementKind")
        .value("SCALAR", ElementKind::Scalar)
        .value("VECTOR", ElementKind::Vector)
        .value("MATRIX", ElementKind::Matrix)
        .value("QUATERNION", ElementKind::Quaternion)
        .value("TRANSFORM", ElementKind::Transform)
        .value("STRUCT", ElementKind::Struct);

    nb::class_<DataType>(module, "DataType")
        .def(
            "__init__",
            [](DataType* dtype,
               ScalarType scalar_type,
               ElementKind kind,
               int32_t rows,
               int32_t columns) { new (dtype) DataType{scalar_type, kind, rows, columns}; },
            "scalar_type"_a,
            "kind"_a = ElementKind::Scalar,
            "rows"_a = 1,
            "columns"_a = 1
        )
        .def(
            "__init__",
            [](DataType* dtype, const nb::type_object& type) {
                new (dtype) DataType(DescribeType(type));
            },
            "type"_a
        )
        .def(nb::init<const DataType&>(), "dtype"_a)
        .def_rw("scalar_type", &DataType::scalar_type)
        .def_rw("kind", &DataType::kind)
        .def_rw("rows", &DataType::rows)
        .def_rw("columns", &DataType::columns)
        .def_prop_ro("name", &DataType::GetName)
        .def_prop_ro("component_count", &DataType::GetComponentCount)
        .def_prop_ro(
            "shape",
            [](const DataType& dtype) {
                return nb::typed<nb::tuple, int, nb::ellipsis>(
                    nb::tuple(nb::cast(dtype.GetShape()))
                );
            }
        )
        .def_prop_ro("size", &DataType::GetSize)
        .def_prop_ro(
            "fields",
            [](const DataType& dtype) {
                return std::vector<StructField>(dtype.fields.begin(), dtype.fields.end());
            }
        )
        .def(nb::self == nb::self, nb::sig("def __eq__(self, other: object, /) -> bool"))
        .def(
            "__hash__",
            [](const DataType& dtype) { return std::hash<std::string>{}(dtype.GetName()); }
        )
        .def("__repr__", [](const DataType& dtype) { return "DataType(" + dtype.GetName() + ")"; });

    nb::class_<StructField>(module, "StructField")
        .def_ro("name", &StructField::name)
        .def_prop_ro("dtype", [](const StructField& field) { return FindDtypeClass(field.dtype); })
        .def_ro("offset", &StructField::offset)
        .def("__repr__", [](const StructField& field) {
            return "StructField(" + std::string(field.name) + ": " + field.dtype.GetName() + ")";
        });

    nb::class_<StructMember>(module, "StructMember")
        .def(
            "__init__",
            [](StructMember* member, const std::string& name, const DtypeArgument& dtype) {
                new (member) StructMember{name, dtype};
            },
            "name"_a,
            "dtype"_a
        )
        .def_rw("name", &StructMember::name)
        .def_prop_rw(
            "dtype",
            [](const StructMember& member) { return FindDtypeClass(member.dtype); },
            [](StructMember& member, const DtypeArgument& dtype) { member.dtype = dtype; }
        )
        .def("__repr__", [](const StructMember& member) {
            return "StructMember(" + member.name + ": " + member.dtype.GetName() + ")";
        });

    module.def("define_struct", &DefineStruct, "name"_a, "members"_a);
    module.def(
        "vector",
        [](int32_t length, const DtypeArgument& dtype) {
            return FindDtypeClass(DescribeVector(length, dtype.scalar_type));
        },
        "length"_a,
        "dtype"_a
    );
    module.def(
        "matrix",
        [](const std::pair<int32_t, int32_t>& shape, const DtypeArgument& dtype) {
            return FindDtypeClass(DescribeMatrix(shape.first, shape.second, dtype.scalar_type));
        },
        "shape"_a,
        "dtype"_a
    );

    nb::implicitly_convertible<nb::type_object, DataType>();
}

void BindKernelParameters(nb::module_& module)
{
    nb::enum_<ParameterKind>(module, "ParameterKind")
        .value("VALUE", ParameterKind::Value)
        .value("POINTER", ParameterKind::Pointer)
        .value("ARRAY", ParameterKind::Array)
        .value("INDEXED_ARRAY", ParameterKind::IndexedArray)
        .value("GRAD_ARRAY", ParameterKind::GradArray)
        .value("APPEND_ARRAY", ParameterKind::AppendArray)
        .value("TEXTURE_1D", ParameterKind::Texture1D)
        .value("TEXTURE_2D", ParameterKind::Texture2D)
        .value("TEXTURE_3D", ParameterKind::Texture3D)
        .value("TEXTURE_CUBE", ParameterKind::TextureCube);

    nb::enum_<TexelEncoding>(module, "TexelEncoding")
        .value("UNORM8", TexelEncoding::Unorm8)
        .value("SNORM8", TexelEncoding::Snorm8)
        .value("UNORM16", TexelEncoding::Unorm16)
        .value("SNORM16", TexelEncoding::Snorm16)
        .value("UINT32", TexelEncoding::Uint32)
        .value("SINT32", TexelEncoding::Sint32)
        .value("FLOAT16", TexelEncoding::Float16)
        .value("FLOAT32", TexelEncoding::Float32)
        .value("SRGB8", TexelEncoding::Srgb8)
        .value("COMPRESSED", TexelEncoding::Compressed)
        .value("ANY", TexelEncoding::Any);

    nb::class_<ParameterType>(module, "ParameterType")
        .def(
            "__init__",
            [](ParameterType* type,
               ParameterKind kind,
               const DtypeArgument& dtype,
               int32_t ndim,
               TexelEncoding encoding) { new (type) ParameterType{kind, dtype, ndim, encoding}; },
            "kind"_a,
            "dtype"_a,
            "ndim"_a = 0,
            "encoding"_a = TexelEncoding::Any
        )
        .def_rw("kind", &ParameterType::kind)
        .def_prop_rw(
            "dtype",
            [](const ParameterType& type) { return FindDtypeClass(type.dtype); },
            [](ParameterType& type, const DtypeArgument& dtype) { type.dtype = dtype; }
        )
        .def_rw("ndim", &ParameterType::ndim)
        .def_rw("encoding", &ParameterType::encoding)
        .def_prop_ro("name", &ParameterType::GetName)
        .def(nb::self == nb::self, nb::sig("def __eq__(self, other: object, /) -> bool"))
        .def("__repr__", [](const ParameterType& type) {
            return "ParameterType(" + type.GetName() + ")";
        });

    nb::class_<KernelParameter>(module, "KernelParameter")
        .def_ro("name", &KernelParameter::name)
        .def_ro("type", &KernelParameter::type)
        .def_ro("offset", &KernelParameter::offset)
        .def("__repr__", [](const KernelParameter& parameter) {
            return "KernelParameter(" + parameter.name + ": " + parameter.type.GetName() + ")";
        });
}

}  // namespace

std::optional<nb::type_object> FindTextureClass(const DataType& dtype)
{
    for (const TextureView& texture_view : ListTextureViews())
    {
        if (texture_view.view == dtype)
            return nb::borrow<nb::type_object>(texture_view.texture);
    }
    return std::nullopt;
}

void BindTypes(nb::module_& module)
{
    BindDataTypes(module);
    BindKernelParameters(module);
}

}  // namespace chrono_compute::python
