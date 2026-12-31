// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/types/DataType.h"

#include <deque>
#include <mutex>
#include <unordered_set>
#include <utility>

namespace chrono_compute {

namespace {

struct DefinedStruct {
    std::string name;
    std::vector<std::string> field_names;
    std::vector<StructField> fields;
    int32_t size;

    DataType Describe() const
    {
        const StructFields span = {fields.data(), fields.data() + fields.size()};
        return {ScalarType::UInt8, ElementKind::Struct, size, 1, span, name.c_str()};
    }
};

const char* NameElementKind(ElementKind kind)
{
    switch (kind)
    {
    case ElementKind::Scalar:
        return "scalar";
    case ElementKind::Vector:
        return "vector";
    case ElementKind::Matrix:
        return "matrix";
    case ElementKind::Quaternion:
        return "quaternion";
    case ElementKind::Transform:
        return "transform";
    case ElementKind::Struct:
        return "struct";
    }
    throw ArgumentError("Unknown element kind {}", static_cast<int>(kind));
}

int32_t MeasureAlignment(const DataType& dtype)
{
    if (dtype.kind != ElementKind::Struct)
        return static_cast<int32_t>(DataType{dtype.scalar_type}.GetSize());

    int32_t alignment = 1;
    for (const StructField& field : dtype.fields)
        alignment = std::max(alignment, MeasureAlignment(field.dtype));
    return alignment;
}

int32_t MeasureExtent(const DataType& dtype)
{
    if (dtype.kind != ElementKind::Struct)
        return static_cast<int32_t>(dtype.GetSize());

    int32_t extent = 0;
    for (const StructField& field : dtype.fields)
        extent = std::max(extent, field.offset + MeasureExtent(field.dtype));
    return extent;
}

int32_t AlignUp(int32_t value, int32_t alignment)
{
    return (value + alignment - 1) / alignment * alignment;
}

void RequireMembers(const std::string& name, const std::vector<StructMember>& members)
{
    if (name.empty() || members.empty())
        throw ArgumentError("A struct needs a name and at least one member");

    std::unordered_set<std::string> names;
    for (const StructMember& member : members)
    {
        if (!names.insert(member.name).second)
            throw ArgumentError("{} has two members named {}", name, member.name);
        if (member.dtype.IsOpaqueStruct())
            throw ArgumentError(
                "{} cannot hold {}, whose fields are unknown", name, member.dtype.GetName()
            );
    }
}

DefinedStruct LayOutStruct(const std::string& name, const std::vector<StructMember>& members)
{
    DefinedStruct defined = {name, {}, {}, 0};
    for (const StructMember& member : members)
        defined.field_names.push_back(member.name);

    int32_t end = 0;
    int32_t alignment = 1;
    for (size_t index = 0; index < members.size(); ++index)
    {
        const DataType& dtype = members[index].dtype;
        const int32_t field_alignment = MeasureAlignment(dtype);
        const int32_t offset = AlignUp(end, field_alignment);
        defined.fields.push_back({defined.field_names[index].c_str(), dtype, offset});
        end = offset + MeasureExtent(dtype);
        alignment = std::max(alignment, field_alignment);
    }
    defined.size = AlignUp(end, alignment);
    return defined;
}

}  // namespace

DataType DefineStruct(const std::string& name, const std::vector<StructMember>& members)
{
    RequireMembers(name, members);
    DefinedStruct candidate = LayOutStruct(name, members);
    const DataType dtype = candidate.Describe();

    static std::mutex mutex;
    static std::deque<DefinedStruct> defined_structs;
    const std::lock_guard<std::mutex> lock(mutex);

    for (const DefinedStruct& defined : defined_structs)
    {
        if (defined.Describe() == dtype)
            return defined.Describe();
    }
    return defined_structs.emplace_back(std::move(candidate)).Describe();
}

DataType DescribeVector(int32_t length, ScalarType scalar_type)
{
    if (length < 1)
        throw ArgumentError("A vector needs at least one component, not {}", length);

    return {scalar_type, ElementKind::Vector, length};
}

DataType DescribeMatrix(int32_t rows, int32_t columns, ScalarType scalar_type)
{
    if (rows < 1 || columns < 1)
        throw ArgumentError(
            "A matrix needs at least one row and column, not {} by {}", rows, columns
        );

    return {scalar_type, ElementKind::Matrix, rows, columns};
}

std::string DataType::GetName() const
{
    const std::string_view layout_name = FindLayoutName(*this);
    if (!layout_name.empty())
        return std::string(layout_name);

    if (IsNamedStruct())
        return struct_name;
    if (kind == ElementKind::Struct)
        return "struct(" + std::to_string(GetSize()) + " bytes)";

    const std::string scalar = DataType{scalar_type}.GetName();
    const std::string shape = std::to_string(rows) + ", " + std::to_string(columns);
    return std::string(NameElementKind(kind)) + "(" + scalar + ", " + shape + ")";
}

}  // namespace chrono_compute
