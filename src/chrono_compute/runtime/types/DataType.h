// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <algorithm>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/types/Matrix.h"
#include "chrono_compute/runtime/types/Quaternion.h"
#include "chrono_compute/runtime/types/Scalar.h"
#include "chrono_compute/runtime/types/Transform.h"
#include "chrono_compute/runtime/types/Vector.h"

namespace chrono_compute {

enum class ScalarType {
    Bool,
    Int8,
    UInt8,
    Int16,
    UInt16,
    Int32,
    UInt32,
    Int64,
    UInt64,
    Float16,
    BFloat16,
    Float32,
    Float64,
};

template <typename Visitor>
decltype(auto) VisitScalarType(ScalarType type, Visitor&& visit)
{
    switch (type)
    {
    case ScalarType::Bool:
        return visit(Bool{});
    case ScalarType::Int8:
        return visit(int8_t{});
    case ScalarType::UInt8:
        return visit(uint8_t{});
    case ScalarType::Int16:
        return visit(int16_t{});
    case ScalarType::UInt16:
        return visit(uint16_t{});
    case ScalarType::Int32:
        return visit(int32_t{});
    case ScalarType::UInt32:
        return visit(uint32_t{});
    case ScalarType::Int64:
        return visit(int64_t{});
    case ScalarType::UInt64:
        return visit(uint64_t{});
    case ScalarType::Float16:
        return visit(Half{});
    case ScalarType::BFloat16:
        return visit(BFloat16{});
    case ScalarType::Float32:
        return visit(float{});
    case ScalarType::Float64:
        return visit(double{});
    }
    throw ArgumentError("Unknown scalar type {}", static_cast<int>(type));
}

enum class ElementKind {
    Scalar,
    Vector,
    Matrix,
    Quaternion,
    Transform,
    Struct,
};

struct StructField;

class StructFields {
  public:
    constexpr StructFields() = default;

    template <size_t N>
    constexpr StructFields(const StructField (&fields)[N])
        : m_begin(fields),
          m_end(fields + N)
    {
    }

    constexpr StructFields(const StructField* begin, const StructField* end)
        : m_begin(begin),
          m_end(end)
    {
    }

    constexpr const StructField* begin() const
    {
        return m_begin;
    }

    constexpr const StructField* end() const
    {
        return m_end;
    }

  private:
    const StructField* m_begin = nullptr;
    const StructField* m_end = nullptr;
};

struct DataType {
    ScalarType scalar_type;
    ElementKind kind = ElementKind::Scalar;
    int32_t rows = 1;
    int32_t columns = 1;
    StructFields fields = {};
    const char* struct_name = "";

    int32_t GetComponentCount() const
    {
        return rows * columns;
    }

    std::vector<int32_t> GetShape() const
    {
        if (kind == ElementKind::Scalar || kind == ElementKind::Struct)
            return {};
        if (kind == ElementKind::Matrix)
            return {rows, columns};
        return {rows};
    }

    size_t GetSize() const
    {
        const size_t scalar_size =
            VisitScalarType(scalar_type, [](auto scalar) { return sizeof(scalar); });
        return scalar_size * static_cast<size_t>(GetComponentCount());
    }

    bool IsDifferentiable() const
    {
        const bool is_real =
            scalar_type == ScalarType::Float32 || scalar_type == ScalarType::Float64;
        return is_real && kind != ElementKind::Struct;
    }

    bool IsOpaqueStruct() const
    {
        return kind == ElementKind::Struct && fields.begin() == fields.end();
    }

    bool IsNamedStruct() const
    {
        return kind == ElementKind::Struct && *struct_name != '\0';
    }

    std::string GetName() const;

    bool operator==(const DataType& other) const;

    bool operator!=(const DataType& other) const
    {
        return !(*this == other);
    }
};

struct StructField {
    const char* name;
    DataType dtype;
    int32_t offset;

    bool operator==(const StructField& other) const
    {
        return std::string_view(name) == other.name && dtype == other.dtype &&
               offset == other.offset;
    }
};

inline bool DataType::operator==(const DataType& other) const
{
    const bool is_same_element = scalar_type == other.scalar_type && kind == other.kind &&
                                 rows == other.rows && columns == other.columns;
    if (!is_same_element)
        return false;
    if (kind != ElementKind::Struct)
        return true;

    const bool is_same_name = std::string_view(struct_name) == other.struct_name;
    return is_same_name &&
           std::equal(fields.begin(), fields.end(), other.fields.begin(), other.fields.end());
}

template <typename T, size_t N>
constexpr DataType DescribeStruct(const StructField (&fields)[N], const char* name = "")
{
    constexpr int32_t size = static_cast<int32_t>(sizeof(T));
    return {ScalarType::UInt8, ElementKind::Struct, size, 1, fields, name};
}

struct StructMember {
    std::string name;
    DataType dtype;
};

DataType DefineStruct(const std::string& name, const std::vector<StructMember>& members);

template <typename T>
inline constexpr DataType dtype_for = {
    ScalarType::UInt8, ElementKind::Struct, static_cast<int32_t>(sizeof(T))
};

template <>
inline constexpr DataType dtype_for<bool> = {ScalarType::Bool};
template <>
inline constexpr DataType dtype_for<Bool> = {ScalarType::Bool};
template <>
inline constexpr DataType dtype_for<int8_t> = {ScalarType::Int8};
template <>
inline constexpr DataType dtype_for<uint8_t> = {ScalarType::UInt8};
template <>
inline constexpr DataType dtype_for<int16_t> = {ScalarType::Int16};
template <>
inline constexpr DataType dtype_for<uint16_t> = {ScalarType::UInt16};
template <>
inline constexpr DataType dtype_for<int32_t> = {ScalarType::Int32};
template <>
inline constexpr DataType dtype_for<uint32_t> = {ScalarType::UInt32};
template <>
inline constexpr DataType dtype_for<int64_t> = {ScalarType::Int64};
template <>
inline constexpr DataType dtype_for<uint64_t> = {ScalarType::UInt64};

template <>
inline constexpr DataType dtype_for<Half> = {ScalarType::Float16};
template <>
inline constexpr DataType dtype_for<BFloat16> = {ScalarType::BFloat16};
template <>
inline constexpr DataType dtype_for<float> = {ScalarType::Float32};
template <>
inline constexpr DataType dtype_for<double> = {ScalarType::Float64};

template <typename T, int N>
inline constexpr DataType dtype_for<Vector<T, N>> = {
    dtype_for<T>.scalar_type, ElementKind::Vector, N
};

template <typename T, int R, int C>
inline constexpr DataType dtype_for<Matrix<T, R, C>> = {
    dtype_for<T>.scalar_type, ElementKind::Matrix, R, C
};

template <typename T>
inline constexpr DataType dtype_for<Quaternion<T>> = {
    dtype_for<T>.scalar_type, ElementKind::Quaternion, 4
};

template <typename T>
inline constexpr DataType dtype_for<Transformation<T>> = {
    dtype_for<T>.scalar_type, ElementKind::Transform, 7
};

struct NamedDataType {
    const char* name;
    DataType dtype;
};

inline constexpr NamedDataType named_dtypes[] = {
    {"bool", dtype_for<Bool>},
    {"int8", dtype_for<int8_t>},
    {"uint8", dtype_for<uint8_t>},
    {"int16", dtype_for<int16_t>},
    {"uint16", dtype_for<uint16_t>},
    {"int32", dtype_for<int32_t>},
    {"uint32", dtype_for<uint32_t>},
    {"int64", dtype_for<int64_t>},
    {"uint64", dtype_for<uint64_t>},
    {"float16", dtype_for<Half>},
    {"bfloat16", dtype_for<BFloat16>},
    {"float32", dtype_for<float>},
    {"float64", dtype_for<double>},

    {"vec2", dtype_for<Vec2>},
    {"vec3", dtype_for<Vec3>},
    {"vec4", dtype_for<Vec4>},
    {"vec2b", dtype_for<Vec2b>},
    {"vec3b", dtype_for<Vec3b>},
    {"vec4b", dtype_for<Vec4b>},
    {"vec2ub", dtype_for<Vec2ub>},
    {"vec3ub", dtype_for<Vec3ub>},
    {"vec4ub", dtype_for<Vec4ub>},
    {"vec2s", dtype_for<Vec2s>},
    {"vec3s", dtype_for<Vec3s>},
    {"vec4s", dtype_for<Vec4s>},
    {"vec2us", dtype_for<Vec2us>},
    {"vec3us", dtype_for<Vec3us>},
    {"vec4us", dtype_for<Vec4us>},
    {"vec2i", dtype_for<Vec2i>},
    {"vec3i", dtype_for<Vec3i>},
    {"vec4i", dtype_for<Vec4i>},
    {"vec2ui", dtype_for<Vec2ui>},
    {"vec3ui", dtype_for<Vec3ui>},
    {"vec4ui", dtype_for<Vec4ui>},
    {"vec2l", dtype_for<Vec2l>},
    {"vec3l", dtype_for<Vec3l>},
    {"vec4l", dtype_for<Vec4l>},
    {"vec2ul", dtype_for<Vec2ul>},
    {"vec3ul", dtype_for<Vec3ul>},
    {"vec4ul", dtype_for<Vec4ul>},
    {"vec2h", dtype_for<Vec2h>},
    {"vec3h", dtype_for<Vec3h>},
    {"vec4h", dtype_for<Vec4h>},
    {"vec2f", dtype_for<Vec2f>},
    {"vec3f", dtype_for<Vec3f>},
    {"vec4f", dtype_for<Vec4f>},
    {"vec2d", dtype_for<Vec2d>},
    {"vec3d", dtype_for<Vec3d>},
    {"vec4d", dtype_for<Vec4d>},

    {"mat22", dtype_for<Mat22>},
    {"mat33", dtype_for<Mat33>},
    {"mat44", dtype_for<Mat44>},
    {"mat22h", dtype_for<Mat22h>},
    {"mat33h", dtype_for<Mat33h>},
    {"mat44h", dtype_for<Mat44h>},
    {"mat22f", dtype_for<Mat22f>},
    {"mat33f", dtype_for<Mat33f>},
    {"mat44f", dtype_for<Mat44f>},
    {"mat22d", dtype_for<Mat22d>},
    {"mat33d", dtype_for<Mat33d>},
    {"mat44d", dtype_for<Mat44d>},

    {"quat", dtype_for<Quat>},
    {"quath", dtype_for<Quath>},
    {"quatf", dtype_for<Quatf>},
    {"quatd", dtype_for<Quatd>},
    {"transform", dtype_for<Transform>},
    {"transformh", dtype_for<Transformh>},
    {"transformf", dtype_for<Transformf>},
    {"transformd", dtype_for<Transformd>},

    {"spatial_vector", dtype_for<SpatialVector>},
    {"spatial_vectorh", dtype_for<SpatialVectorh>},
    {"spatial_vectorf", dtype_for<SpatialVectorf>},
    {"spatial_vectord", dtype_for<SpatialVectord>},
    {"spatial_matrix", dtype_for<SpatialMatrix>},
    {"spatial_matrixh", dtype_for<SpatialMatrixh>},
    {"spatial_matrixf", dtype_for<SpatialMatrixf>},
    {"spatial_matrixd", dtype_for<SpatialMatrixd>},
};

constexpr std::string_view FindLayoutName(const DataType& dtype)
{
    for (const NamedDataType& named : named_dtypes)
    {
        const DataType& layout = named.dtype;
        const bool is_same_layout = layout.scalar_type == dtype.scalar_type &&
                                    layout.kind == dtype.kind && layout.rows == dtype.rows &&
                                    layout.columns == dtype.columns;
        if (is_same_layout)
            return named.name;
    }
    return {};
}

DataType DescribeVector(int32_t length, ScalarType scalar_type);
DataType DescribeMatrix(int32_t rows, int32_t columns, ScalarType scalar_type);

}  // namespace chrono_compute
