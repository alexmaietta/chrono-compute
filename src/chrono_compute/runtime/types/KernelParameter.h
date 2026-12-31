// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <cstdint>
#include <string>

#include "chrono_compute/runtime/types/ArrayView.h"
#include "chrono_compute/runtime/types/DataType.h"
#include "chrono_compute/runtime/types/TextureView.h"

namespace chrono_compute {

enum class ParameterKind {
    Value,
    Pointer,
    Array,
    IndexedArray,
    GradArray,
    AppendArray,
    Texture1D,
    Texture2D,
    Texture3D,
    TextureCube,
};

inline std::string NameTextureView(const DataType& dtype, TexelEncoding encoding)
{
    for (const TexelEncodingName& named : texel_encoding_names)
    {
        const bool names_a_type_argument =
            named.encoding == encoding && encoding != TexelEncoding::Any;
        if (names_a_type_argument)
            return dtype.GetName() + "<" + named.name + ">";
    }
    return dtype.GetName();
}

struct ParameterType {
    ParameterKind kind;
    DataType dtype;
    int32_t ndim = 0;
    TexelEncoding encoding = TexelEncoding::Any;

    bool Accepts(const ParameterType& argument) const
    {
        const bool takes_any_encoding = encoding == TexelEncoding::Any;
        const bool extends_array =
            kind == ParameterKind::GradArray || kind == ParameterKind::AppendArray;
        const bool takes_kind =
            kind == argument.kind || (extends_array && argument.kind == ParameterKind::Array);
        if (!takes_kind || ndim != argument.ndim)
            return false;
        if (!takes_any_encoding && encoding != argument.encoding)
            return false;
        if (dtype == argument.dtype)
            return true;

        const bool are_structs =
            dtype.kind == ElementKind::Struct && argument.dtype.kind == ElementKind::Struct;
        const bool has_opaque_side = dtype.IsOpaqueStruct() || argument.dtype.IsOpaqueStruct();
        return are_structs && has_opaque_side && dtype.GetSize() == argument.dtype.GetSize();
    }

    size_t GetSize() const
    {
        const size_t shape_and_strides = 2 * sizeof(int32_t) * static_cast<size_t>(ndim);
        const size_t array_view_size = sizeof(uint64_t) + shape_and_strides;
        switch (kind)
        {
        case ParameterKind::Pointer:
            return sizeof(uint64_t);
        case ParameterKind::Array:
            return array_view_size;
        case ParameterKind::IndexedArray: {
            const size_t indices_and_shape =
                (sizeof(uint64_t) + sizeof(int32_t)) * indexed_array_dimension_count;
            return array_view_size + indices_and_shape;
        }
        case ParameterKind::GradArray:
            return 2 * array_view_size;
        case ParameterKind::AppendArray:
            return array_view_size + 2 * sizeof(uint64_t);
        case ParameterKind::Value:
        case ParameterKind::Texture1D:
        case ParameterKind::Texture2D:
        case ParameterKind::Texture3D:
        case ParameterKind::TextureCube:
            break;
        }
        return dtype.GetSize();
    }

    std::string GetName() const
    {
        switch (kind)
        {
        case ParameterKind::Pointer:
            return "DevicePointer<" + dtype.GetName() + ">";
        case ParameterKind::Array:
            return "ArrayView<" + dtype.GetName() + ", " + std::to_string(ndim) + ">";
        case ParameterKind::IndexedArray:
            return "IndexedArrayView<" + dtype.GetName() + ", " + std::to_string(ndim) + ">";
        case ParameterKind::GradArray:
            return "GradArrayView<" + dtype.GetName() + ", " + std::to_string(ndim) + ">";
        case ParameterKind::AppendArray:
            return "AppendArrayView<" + dtype.GetName() + ">";
        case ParameterKind::Texture1D:
        case ParameterKind::Texture2D:
        case ParameterKind::Texture3D:
            return NameTextureView(dtype, encoding);
        case ParameterKind::Value:
        case ParameterKind::TextureCube:
            break;
        }
        return dtype.GetName();
    }

    bool operator==(const ParameterType& other) const
    {
        return kind == other.kind && dtype == other.dtype && ndim == other.ndim &&
               encoding == other.encoding;
    }

    bool operator!=(const ParameterType& other) const
    {
        return !(*this == other);
    }
};

struct KernelParameter {
    std::string name;
    ParameterType type;
    size_t offset = 0;
};

}  // namespace chrono_compute
