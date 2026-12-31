// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/module/SlangTypes.h"

#include <sstream>
#include <unordered_set>

#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/types/TextureView.h"

namespace chrono_compute {

namespace {

const char* NameSlangScalar(ScalarType scalar_type)
{
    switch (scalar_type)
    {
    case ScalarType::Bool:
        return "Bool";
    case ScalarType::Int8:
        return "int8_t";
    case ScalarType::UInt8:
        return "uint8_t";
    case ScalarType::Int16:
        return "int16_t";
    case ScalarType::UInt16:
        return "uint16_t";
    case ScalarType::Int32:
        return "int";
    case ScalarType::UInt32:
        return "uint";
    case ScalarType::Int64:
        return "int64_t";
    case ScalarType::UInt64:
        return "uint64_t";
    case ScalarType::Float16:
        return "half";
    case ScalarType::BFloat16:
        return "BFloat16";
    case ScalarType::Float32:
        return "float";
    case ScalarType::Float64:
        return "double";
    }
    throw ArgumentError("Unknown scalar type {}", static_cast<int>(scalar_type));
}

void DeclareStruct(
    const DataType& dtype,
    std::ostringstream& text,
    std::unordered_set<std::string>& declared
)
{
    if (!declared.insert(dtype.struct_name).second)
        return;

    for (const StructField& field : dtype.fields)
    {
        if (field.dtype.kind == ElementKind::Struct)
            DeclareStruct(field.dtype, text, declared);
    }

    text << "struct " << dtype.struct_name << "\n{\n";
    for (const StructField& field : dtype.fields)
        text << "    " << NameSlangType(field.dtype) << " " << field.name << ";\n";
    text << "};\n\n";
}

}  // namespace

std::string NameSlangType(const DataType& dtype)
{
    constexpr int32_t largest_builtin_extent = 4;
    const char* scalar = NameSlangScalar(dtype.scalar_type);

    switch (dtype.kind)
    {
    case ElementKind::Scalar:
        return scalar;
    case ElementKind::Vector: {
        const bool is_builtin = dtype.rows <= largest_builtin_extent;
        return FormatText("{}<{}, {}>", is_builtin ? "vector" : "Vector", scalar, dtype.rows);
    }
    case ElementKind::Matrix: {
        const bool is_builtin =
            dtype.rows <= largest_builtin_extent && dtype.columns <= largest_builtin_extent;
        return FormatText(
            "{}<{}, {}, {}>", is_builtin ? "matrix" : "Matrix", scalar, dtype.rows, dtype.columns
        );
    }
    case ElementKind::Quaternion:
        return FormatText("Quaternion<{}>", scalar);
    case ElementKind::Transform:
        return FormatText("Transformation<{}>", scalar);
    case ElementKind::Struct:
        return dtype.struct_name;
    }
    throw ArgumentError("Unknown element kind {}", static_cast<int>(dtype.kind));
}

std::string DeclareStructs(const std::vector<DataType>& structs)
{
    if (structs.empty())
        return "";

    std::ostringstream text;
    text << "#include \"chrono_compute/runtime/types/Matrix.h\"\n";
    text << "#include \"chrono_compute/runtime/texture/TextureSampling.slang\"\n";
    text << "#include \"chrono_compute/runtime/types/Transform.h\"\n\n";

    std::unordered_set<std::string> declared;
    for (const DataType& view : texture_view_dtypes)
        declared.insert(view.struct_name);
    for (const DataType& dtype : structs)
    {
        if (dtype.kind != ElementKind::Struct || dtype.IsOpaqueStruct())
            throw ArgumentError(
                "Modules declare structs with known fields, not {}", dtype.GetName()
            );
        DeclareStruct(dtype, text, declared);
    }

    text << "#line 1 \"module.slang\"\n";
    return text.str();
}

}  // namespace chrono_compute
