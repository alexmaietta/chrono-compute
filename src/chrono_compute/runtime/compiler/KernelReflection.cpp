// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/compiler/KernelReflection.h"

#include <algorithm>
#include <optional>
#include <string>
#include <string_view>

#include <slang-com-ptr.h>

#include "chrono_compute/runtime/core/ContentHash.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/types/Prelude.h"
#include "chrono_compute/runtime/types/TextureView.h"

namespace chrono_compute {

namespace {

using TypeKind = slang::TypeReflection::Kind;
using SlangScalar = slang::TypeReflection::ScalarType;

constexpr const char* math_namespace = "::chrono_compute::";

struct ScalarMapping {
    SlangScalar slang;
    ScalarType scalar;
};

constexpr ScalarMapping scalar_mappings[] = {
    {SlangScalar::Int8, ScalarType::Int8},
    {SlangScalar::UInt8, ScalarType::UInt8},
    {SlangScalar::Int16, ScalarType::Int16},
    {SlangScalar::UInt16, ScalarType::UInt16},
    {SlangScalar::Int32, ScalarType::Int32},
    {SlangScalar::UInt32, ScalarType::UInt32},
    {SlangScalar::Int64, ScalarType::Int64},
    {SlangScalar::UInt64, ScalarType::UInt64},
    {SlangScalar::Float16, ScalarType::Float16},
    {SlangScalar::Float32, ScalarType::Float32},
    {SlangScalar::Float64, ScalarType::Float64},
};

struct CppScalar {
    ScalarType scalar;
    const char* name;
};

constexpr CppScalar cpp_scalars[] = {
    {ScalarType::Bool, "::chrono_compute::Bool"},
    {ScalarType::Int8, "int8_t"},
    {ScalarType::UInt8, "uint8_t"},
    {ScalarType::Int16, "int16_t"},
    {ScalarType::UInt16, "uint16_t"},
    {ScalarType::Int32, "int32_t"},
    {ScalarType::UInt32, "uint32_t"},
    {ScalarType::Int64, "int64_t"},
    {ScalarType::UInt64, "uint64_t"},
    {ScalarType::Float16, "::chrono_compute::Half"},
    {ScalarType::BFloat16, "::chrono_compute::BFloat16"},
    {ScalarType::Float32, "float"},
    {ScalarType::Float64, "double"},
};

std::optional<ScalarType> FindScalarType(SlangScalar slang)
{
    for (const ScalarMapping& mapping : scalar_mappings)
    {
        if (mapping.slang == slang)
            return mapping.scalar;
    }
    return std::nullopt;
}

std::string NameCppScalar(ScalarType scalar)
{
    for (const CppScalar& cpp_scalar : cpp_scalars)
    {
        if (cpp_scalar.scalar == scalar)
            return cpp_scalar.name;
    }
    throw ArgumentError("Scalar type {} has no C++ name", static_cast<int>(scalar));
}

std::string NameCppElement(const DataType& dtype)
{
    const std::string scalar = NameCppScalar(dtype.scalar_type);
    const std::string rows = std::to_string(dtype.rows);
    const std::string columns = std::to_string(dtype.columns);
    switch (dtype.kind)
    {
    case ElementKind::Vector:
        return math_namespace + std::string("Vector<") + scalar + ", " + rows + ">";
    case ElementKind::Matrix:
        return math_namespace + std::string("Matrix<") + scalar + ", " + rows + ", " + columns +
               ">";
    case ElementKind::Quaternion:
        return math_namespace + std::string("Quaternion<") + scalar + ">";
    case ElementKind::Transform:
        return math_namespace + std::string("Transformation<") + scalar + ">";
    default:
        return scalar;
    }
}

std::optional<ScalarType> FindLeafScalar(slang::TypeLayoutReflection& type)
{
    switch (type.getKind())
    {
    case TypeKind::Scalar:
    case TypeKind::Vector:
    case TypeKind::Matrix:
        return FindScalarType(type.getScalarType());
    case TypeKind::Array:
        return FindLeafScalar(*type.getElementTypeLayout());
    case TypeKind::Struct:
        if (type.getFieldCount() == 0)
            return std::nullopt;
        return FindLeafScalar(*type.getFieldByIndex(0)->getTypeLayout());
    default:
        return std::nullopt;
    }
}

int32_t CountFirstFieldItems(slang::TypeLayoutReflection& type)
{
    return static_cast<int32_t>(type.getFieldByIndex(0)->getTypeLayout()->getElementCount());
}

std::optional<DataType> DescribeMathStruct(slang::TypeLayoutReflection& type)
{
    const std::string name = type.getName();
    if (name == "Bool")
        return dtype_for<Bool>;
    if (name == "BFloat16")
        return dtype_for<BFloat16>;

    const std::optional<ScalarType> scalar = FindLeafScalar(type);
    if (!scalar)
        return std::nullopt;

    if (name == "Quaternion")
        return DataType{*scalar, ElementKind::Quaternion, dtype_for<Quat>.rows};
    if (name == "Transformation")
        return DataType{*scalar, ElementKind::Transform, dtype_for<Transform>.rows};
    if (name == "Vector")
        return DataType{*scalar, ElementKind::Vector, CountFirstFieldItems(type)};
    if (name == "Matrix")
    {
        slang::TypeLayoutReflection& rows = *type.getFieldByIndex(0)->getTypeLayout();
        const int32_t column_count = CountFirstFieldItems(*rows.getElementTypeLayout());
        return DataType{*scalar, ElementKind::Matrix, CountFirstFieldItems(type), column_count};
    }
    return std::nullopt;
}

}  // namespace

std::optional<DataType> DescribeMathElement(slang::TypeLayoutReflection& type)
{
    if (type.getKind() == TypeKind::Struct)
        return DescribeMathStruct(type);

    const std::optional<ScalarType> scalar = FindScalarType(type.getScalarType());
    if (!scalar)
        return std::nullopt;

    const int32_t row_count = static_cast<int32_t>(type.getRowCount());
    const int32_t column_count = static_cast<int32_t>(type.getColumnCount());
    switch (type.getKind())
    {
    case TypeKind::Scalar:
        return DataType{*scalar};
    case TypeKind::Vector:
        return DataType{*scalar, ElementKind::Vector, static_cast<int32_t>(type.getElementCount())};
    case TypeKind::Matrix:
        return DataType{*scalar, ElementKind::Matrix, row_count, column_count};
    default:
        return std::nullopt;
    }
}

namespace {

struct ViewKind {
    const char* name;
    ParameterKind kind;
};

constexpr ViewKind view_kinds[] = {
    {"ArrayView", ParameterKind::Array},
    {"IndexedArrayView", ParameterKind::IndexedArray},
    {"GradArrayView", ParameterKind::GradArray},
    {"AppendArrayView", ParameterKind::AppendArray},
};

constexpr ViewKind texture_view_kinds[] = {
    {"Texture1DView", ParameterKind::Texture1D},
    {"Texture2DView", ParameterKind::Texture2D},
    {"Texture3DView", ParameterKind::Texture3D},
    {"TextureCubeView", ParameterKind::TextureCube},
};

template <size_t N>
std::optional<ViewKind> FindNamedKind(slang::TypeLayoutReflection& type, const ViewKind (&kinds)[N])
{
    if (type.getKind() != TypeKind::Struct)
        return std::nullopt;

    const std::string name = type.getName();
    for (const ViewKind& kind : kinds)
    {
        if (name == kind.name)
            return kind;
    }
    return std::nullopt;
}

std::optional<ViewKind> FindViewKind(slang::TypeLayoutReflection& type)
{
    return FindNamedKind(type, view_kinds);
}

std::optional<ViewKind> FindTextureViewKind(slang::TypeLayoutReflection& type)
{
    return FindNamedKind(type, texture_view_kinds);
}

struct ViewLayout {
    ViewKind kind;
    slang::TypeLayoutReflection& element;
    int32_t dimension_count;
};

ViewLayout ReadView(slang::TypeLayoutReflection& type, const ViewKind& kind)
{
    slang::TypeLayoutReflection& array =
        kind.kind == ParameterKind::Array ? type : *type.getFieldByIndex(0)->getTypeLayout();
    slang::TypeLayoutReflection& data = *array.getFieldByIndex(0)->getTypeLayout();
    slang::TypeLayoutReflection& shape = *array.getFieldByIndex(1)->getTypeLayout();
    return {kind, *data.getElementTypeLayout(), static_cast<int32_t>(shape.getElementCount())};
}

std::optional<std::string> NameCppType(slang::TypeLayoutReflection& type);

std::optional<std::string> NamePointer(slang::TypeLayoutReflection& type)
{
    const std::optional<std::string> pointee = NameCppType(*type.getElementTypeLayout());
    if (!pointee)
        return std::nullopt;
    return "::chrono_compute::DevicePointer<" + *pointee + ">";
}

std::optional<std::string> NameView(const ViewLayout& view)
{
    const std::optional<std::string> element = NameCppType(view.element);
    if (!element)
        return std::nullopt;

    const bool has_one_dimension = view.kind.kind == ParameterKind::AppendArray;
    const std::string dimension_count =
        has_one_dimension ? "" : ", " + std::to_string(view.dimension_count);
    return "::chrono_compute::" + std::string(view.kind.name) + "<" + *element + dimension_count +
           ">";
}

std::string NameSlangType(slang::TypeReflection& type)
{
    Slang::ComPtr<ISlangBlob> blob;
    type.getFullName(blob.writeRef());
    return std::string(static_cast<const char*>(blob->getBufferPointer()), blob->getBufferSize());
}

std::string QualifyStruct(slang::TypeLayoutReflection& type)
{
    std::string name = NameSlangType(*type.getType());

    for (size_t dot = name.find('.'); dot != std::string::npos; dot = name.find('.', dot))
        name.replace(dot, 1, "::");
    return "::" + name;
}

std::optional<std::string> NameCppType(slang::TypeLayoutReflection& type)
{
    if (type.getKind() == TypeKind::Pointer)
        return NamePointer(type);
    if (const std::optional<ViewKind> view_kind = FindViewKind(type))
        return NameView(ReadView(type, *view_kind));
    if (const std::optional<ViewKind> texture = FindTextureViewKind(type))
        return math_namespace + std::string(texture->name);

    if (const std::optional<DataType> math = DescribeMathElement(type))
        return NameCppElement(*math);
    if (type.getKind() == TypeKind::Struct)
        return QualifyStruct(type);
    return std::nullopt;
}

DataType DescribeElement(slang::TypeLayoutReflection& type)
{
    if (const std::optional<DataType> math = DescribeMathElement(type))
        return *math;
    return {ScalarType::UInt8, ElementKind::Struct, static_cast<int32_t>(type.getStride())};
}

std::string NameUserStruct(slang::TypeLayoutReflection& type)
{
    const bool is_user_struct = type.getKind() == TypeKind::Struct && !DescribeMathStruct(type);
    return is_user_struct ? type.getName() : "";
}

slang::TypeLayoutReflection& FindElementType(slang::TypeLayoutReflection& type)
{
    if (type.getKind() == TypeKind::Pointer)
        return *type.getElementTypeLayout();
    if (const std::optional<ViewKind> view_kind = FindViewKind(type))
        return ReadView(type, *view_kind).element;
    return type;
}

bool HoldsResources(slang::TypeLayoutReflection& type)
{
    const bool is_view =
        type.getKind() == TypeKind::Pointer || FindViewKind(type) || FindTextureViewKind(type);
    if (is_view)
        return true;
    if (type.getKind() == TypeKind::Array)
        return HoldsResources(*type.getElementTypeLayout());
    if (type.getKind() != TypeKind::Struct)
        return false;

    for (unsigned int index = 0; index < type.getFieldCount(); ++index)
    {
        if (HoldsResources(*type.getFieldByIndex(index)->getTypeLayout()))
            return true;
    }
    return false;
}

bool PointsToResources(slang::TypeLayoutReflection& type)
{
    const std::optional<ViewKind> view_kind = FindViewKind(type);
    const bool is_pointer = type.getKind() == TypeKind::Pointer;
    const bool is_array = view_kind && view_kind->kind == ParameterKind::Array;
    return (is_pointer || is_array) && HoldsResources(FindElementType(type));
}

TexelEncoding ReadTexelEncoding(slang::TypeLayoutReflection& type)
{
    slang::GenericReflection* generic = type.getType()->getGenericContainer();
    if (!generic || generic->getTypeParameterCount() == 0)
        return TexelEncoding::Any;

    const std::string name = generic->getConcreteType(generic->getTypeParameter(0))->getName();
    for (const TexelEncodingName& named : texel_encoding_names)
    {
        if (name == named.name)
            return named.encoding;
    }
    throw ArgumentError(
        "{} reads texels as {}, use AnyTexels or one of the texel encodings of chrono_compute",
        type.getName(),
        name
    );
}

ParameterType DescribeParameterType(slang::TypeLayoutReflection& type)
{
    if (type.getKind() == TypeKind::Pointer)
        return {ParameterKind::Pointer, DescribeElement(*type.getElementTypeLayout())};
    if (const std::optional<ViewKind> texture = FindTextureViewKind(type))
        return {texture->kind, DescribeElement(type), 0, ReadTexelEncoding(type)};
    const std::optional<ViewKind> view_kind = FindViewKind(type);
    if (!view_kind)
        return {ParameterKind::Value, DescribeElement(type)};

    const ViewLayout view = ReadView(type, *view_kind);
    return {view_kind->kind, DescribeElement(view.element), view.dimension_count};
}

class StructCollector {
  public:
    void Collect(slang::TypeLayoutReflection& type)
    {
        switch (type.getKind())
        {
        case TypeKind::Struct:
            CollectStruct(type);
            break;
        case TypeKind::Pointer:
        case TypeKind::Array:
            if (slang::TypeLayoutReflection* element = type.getElementTypeLayout())
                Collect(*element);
            break;
        default:
            break;
        }
    }

    std::vector<StructLayout> TakeStructs()
    {
        return std::move(m_structs);
    }

  private:
    void CollectStruct(slang::TypeLayoutReflection& type)
    {
        if (DescribeMathStruct(type))
            return;

        const std::optional<std::string> cpp_name = NameCppType(type);
        if (!cpp_name || IsCollected(*cpp_name))
            return;

        const bool is_view = FindViewKind(type) || FindTextureViewKind(type);
        StructLayout layout = {
            type.getName(), *cpp_name, type.getStride(), {}, !is_view && HoldsResources(type)
        };
        for (unsigned int index = 0; index < type.getFieldCount(); ++index)
        {
            slang::VariableLayoutReflection& field = *type.getFieldByIndex(index);
            slang::TypeLayoutReflection& field_type = *field.getTypeLayout();
            if (!is_view)
                layout.fields.push_back(
                    {field.getName(),
                     field.getOffset(),
                     field_type.getSize(),
                     DescribeMathElement(field_type),
                     NameUserStruct(field_type),
                     PointsToResources(field_type)}
                );
            Collect(field_type);
        }
        m_structs.push_back(std::move(layout));
    }

    bool IsCollected(const std::string& cpp_name) const
    {
        return std::any_of(m_structs.begin(), m_structs.end(), [&](const StructLayout& collected) {
            return collected.cpp_name == cpp_name;
        });
    }

    std::vector<StructLayout> m_structs;
};

void RejectGlobalParameters(slang::ProgramLayout& program)
{
    for (unsigned int index = 0; index < program.getParameterCount(); ++index)
    {
        slang::VariableLayoutReflection& parameter = *program.getParameterByIndex(index);
        const slang::ParameterCategory category = parameter.getCategory();
        const bool is_specialization_constant =
            category == slang::ParameterCategory::SpecializationConstant;
        const bool is_device_binding = category == slang::ParameterCategory::DescriptorTableSlot &&
                                       parameter.getBindingSpace() == device_binding_space;
        if (!is_specialization_constant && !is_device_binding)
            throw ArgumentError(
                "Global parameter {} is not supported, pass it to the kernel as a uniform "
                "parameter",
                parameter.getName()
            );
    }
}

CompiledParameter ReflectParameter(
    slang::VariableLayoutReflection& parameter,
    const std::string& kernel
)
{
    slang::TypeLayoutReflection& type = *parameter.getTypeLayout();
    const std::optional<std::string> cpp_type = NameCppType(type);
    if (!cpp_type)
        throw ArgumentError(
            "Parameter {} of {} has a type with no C++ counterpart, use a scalar with Bool in "
            "place "
            "of bool, a vector, matrix, quaternion or transformation, a struct, "
            "a DevicePointer, an ArrayView, a GradArrayView, an IndexedArrayView, "
            "an AppendArrayView or a texture view",
            parameter.getName(),
            kernel
        );

    const KernelParameter signature = {
        parameter.getName(), DescribeParameterType(type), parameter.getOffset()
    };
    slang::TypeLayoutReflection& element = FindElementType(type);
    return {signature, *cpp_type, NameUserStruct(element), HoldsResources(element)};
}

size_t RoundToPushConstantSize(size_t size)
{
    constexpr size_t push_constant_alignment = 4;
    return (size + push_constant_alignment - 1) / push_constant_alignment * push_constant_alignment;
}

uint32_t FindMaxRegisters(slang::EntryPointReflection& entry)
{
    slang::FunctionReflection& function = *entry.getFunction();
    for (unsigned int index = 0; index < function.getUserAttributeCount(); ++index)
    {
        slang::UserAttribute& attribute = *function.getUserAttributeByIndex(index);
        int count = 0;
        const bool is_limit = attribute.getName() == std::string_view("CudaMaxRegisters") &&
                              SLANG_SUCCEEDED(attribute.getArgumentValueInt(0, &count));
        if (is_limit)
            return static_cast<uint32_t>(count);
    }
    return unlimited_registers;
}

std::string FindSemantic(slang::VariableLayoutReflection& parameter)
{
    const char* semantic = parameter.getSemanticName();
    return semantic ? semantic : "";
}

bool IsStageValue(slang::VariableLayoutReflection& parameter)
{
    const slang::ParameterCategory category = parameter.getCategory();
    const bool comes_from_last_stage = category == slang::ParameterCategory::VaryingInput;
    return comes_from_last_stage || !FindSemantic(parameter).empty();
}

void AddRanges(
    std::vector<ParameterRange>& ranges,
    slang::TypeLayoutReflection& type,
    size_t offset
)
{
    switch (type.getKind())
    {
    case TypeKind::Struct:
        for (unsigned int index = 0; index < type.getFieldCount(); ++index)
        {
            slang::VariableLayoutReflection& field = *type.getFieldByIndex(index);
            AddRanges(ranges, *field.getTypeLayout(), offset + field.getOffset());
        }
        return;
    case TypeKind::Array:
        for (size_t index = 0; index < type.getElementCount(); ++index)
            AddRanges(
                ranges,
                *type.getElementTypeLayout(),
                offset + index * type.getElementStride(SLANG_PARAMETER_CATEGORY_UNIFORM)
            );
        return;
    case TypeKind::Matrix: {
        const size_t row_size = type.getSize() / type.getRowCount();
        for (unsigned int row = 0; row < type.getRowCount(); ++row)
            ranges.push_back({offset + row * row_size, row_size});
        return;
    }
    default:
        ranges.push_back({offset, type.getSize()});
    }
}

CompiledKernel ReflectKernel(slang::EntryPointReflection& entry, StructCollector& structs)
{
    constexpr SlangUInt axis_count = 3;
    SlangUInt block_shape[axis_count] = {};
    entry.getComputeThreadGroupSize(axis_count, block_shape);

    CompiledKernel kernel = {entry.getName(), {}, 0, {}, 0, FindMaxRegisters(entry), {}, false, {}};
    kernel.is_differentiable =
        entry.getFunction()->findModifier(slang::Modifier::Differentiable) != nullptr;
    std::copy(std::begin(block_shape), std::end(block_shape), kernel.block_shape.begin());

    for (unsigned int index = 0; index < entry.getParameterCount(); ++index)
    {
        slang::VariableLayoutReflection& parameter = *entry.getParameterByIndex(index);
        kernel.entry_parameters.push_back(
            {parameter.getName(),
             NameSlangType(*parameter.getTypeLayout()->getType()),
             FindSemantic(parameter)}
        );
        if (IsStageValue(parameter))
            continue;

        const bool waits_for_type_arguments =
            parameter.getTypeLayout()->getKind() == TypeKind::None;
        if (waits_for_type_arguments)
            throw ArgumentError(
                "Parameter {} of {} has a type that depends on the kernel's type parameters, so "
                "its layout is unknown until the kernel is specialized",
                parameter.getName(),
                kernel.name
            );

        if (parameter.getCategory() != slang::ParameterCategory::Uniform)
            throw ArgumentError(
                "Parameter {} of {} holds resources, pass buffers as DevicePointer instead",
                parameter.getName(),
                kernel.name
            );

        kernel.parameters.push_back(ReflectParameter(parameter, kernel.name));
        kernel.parameter_offsets.push_back(parameter.getOffset());
        AddRanges(kernel.parameter_ranges, *parameter.getTypeLayout(), parameter.getOffset());
        structs.Collect(*parameter.getTypeLayout());

        const size_t end = parameter.getOffset() + parameter.getTypeLayout()->getSize();
        kernel.parameter_size = std::max(kernel.parameter_size, RoundToPushConstantSize(end));
    }
    return kernel;
}

ParameterKind FindPatternKind(slang::TypeReflection& type)
{
    if (type.getKind() == TypeKind::Pointer)
        return ParameterKind::Pointer;

    const std::string name = type.getName() ? type.getName() : "";
    for (const ViewKind& kind : view_kinds)
    {
        if (name == kind.name)
            return kind.kind;
    }
    for (const ViewKind& kind : texture_view_kinds)
    {
        if (name == kind.name)
            return kind.kind;
    }
    return ParameterKind::Value;
}

std::string FindTypeParameter(
    slang::TypeReflection& type,
    const std::vector<std::string>& type_parameters
)
{
    const auto name_type_parameter = [&](slang::TypeReflection* candidate) -> std::string {
        if (!candidate || !candidate->getName())
            return "";
        const std::string name = candidate->getName();
        const bool is_type_parameter =
            std::find(type_parameters.begin(), type_parameters.end(), name) !=
            type_parameters.end();
        return is_type_parameter ? name : "";
    };

    const std::string direct = name_type_parameter(&type);
    slang::GenericReflection* generic = type.getGenericContainer();
    if (!direct.empty() || !generic || generic->getTypeParameterCount() == 0)
        return direct;
    return name_type_parameter(generic->getConcreteType(generic->getTypeParameter(0)));
}

std::vector<std::string> ListTypeParameters(slang::FunctionReflection& function)
{
    std::vector<std::string> names;
    slang::GenericReflection* generic = function.getGenericContainer();
    if (!generic)
        return names;
    for (unsigned int index = 0; index < generic->getTypeParameterCount(); ++index)
        names.push_back(generic->getTypeParameter(index)->getName());
    return names;
}

GenericKernelSignature ReflectGenericKernel(slang::EntryPointReflection& entry)
{
    constexpr SlangUInt axis_count = 3;
    SlangUInt block_shape[axis_count] = {};
    entry.getComputeThreadGroupSize(axis_count, block_shape);

    slang::FunctionReflection& function = *entry.getFunction();
    GenericKernelSignature kernel = {entry.getName(), {}, ListTypeParameters(function), {}};
    std::copy(std::begin(block_shape), std::end(block_shape), kernel.block_shape.begin());

    for (unsigned int index = 0; index < entry.getParameterCount(); ++index)
    {
        slang::VariableLayoutReflection& parameter = *entry.getParameterByIndex(index);
        const bool is_system_value = parameter.getSemanticName() != nullptr;
        if (is_system_value)
            continue;

        slang::TypeReflection& type = *function.getParameterByIndex(index)->getType();
        kernel.parameters.push_back(
            {parameter.getName(),
             FindPatternKind(type),
             FindTypeParameter(type, kernel.type_parameters)}
        );
    }
    return kernel;
}

}  // namespace

std::vector<GenericKernelSignature> ReflectGenericKernels(slang::ProgramLayout& program)
{
    std::vector<GenericKernelSignature> kernels;
    for (SlangUInt index = 0; index < program.getEntryPointCount(); ++index)
        kernels.push_back(ReflectGenericKernel(*program.getEntryPointByIndex(index)));
    return kernels;
}

TypeParameters ReflectTypeParameters(slang::ProgramLayout& program, const std::string& kernel)
{
    slang::EntryPointReflection& entry = *program.findEntryPointByName(kernel.c_str());
    slang::GenericReflection& generic = *entry.getFunction()->getGenericContainer();

    std::string declarations;
    std::string names;
    for (unsigned int index = 0; index < generic.getTypeParameterCount(); ++index)
    {
        slang::VariableReflection* parameter = generic.getTypeParameter(index);

        std::string constraints;
        for (unsigned int constraint = 0;
             constraint < generic.getTypeParameterConstraintCount(parameter);
             ++constraint)
            constraints +=
                (constraints.empty() ? " : " : " & ") +
                NameSlangType(*generic.getTypeParameterConstraintType(parameter, constraint));

        const std::string separator = index == 0 ? "" : ", ";
        declarations += separator + parameter->getName() + constraints;
        names += separator + parameter->getName();
    }
    return {"<" + declarations + ">", "<" + names + ">"};
}

bool RunsOnGraphicsQueue(slang::EntryPointReflection& entry)
{
    return entry.getStage() != SLANG_STAGE_COMPUTE;
}

ModuleReflection ReflectModule(slang::ProgramLayout& program)
{
    RejectGlobalParameters(program);

    StructCollector structs;
    ModuleReflection reflection;
    for (SlangUInt index = 0; index < program.getEntryPointCount(); ++index)
    {
        slang::EntryPointReflection& entry = *program.getEntryPointByIndex(index);
        std::vector<CompiledKernel>& group =
            RunsOnGraphicsQueue(entry) ? reflection.shaders : reflection.kernels;
        group.push_back(ReflectKernel(entry, structs));
    }
    reflection.structs = structs.TakeStructs();
    return reflection;
}

MetalReflection ReflectMetalKernel(slang::ProgramLayout& program)
{
    slang::EntryPointReflection& entry = *program.getEntryPointByIndex(0);
    const size_t slot = entry.getVarLayout()->getOffset(slang::ParameterCategory::MetalBuffer);

    MetalReflection reflection = {static_cast<uint32_t>(slot), {}};
    for (unsigned int index = 0; index < entry.getParameterCount(); ++index)
    {
        slang::VariableLayoutReflection& parameter = *entry.getParameterByIndex(index);
        if (!IsStageValue(parameter))
            AddRanges(
                reflection.parameter_ranges, *parameter.getTypeLayout(), parameter.getOffset()
            );
    }
    return reflection;
}

uint64_t HashSignature(const CompiledKernel& kernel)
{
    ContentHash hash;
    hash.Append(kernel.block_shape.data(), sizeof(kernel.block_shape));
    hash.Append(&kernel.parameter_size, sizeof(kernel.parameter_size));
    for (const CompiledParameter& parameter : kernel.parameters)
    {
        hash.Append(parameter.signature.name);
        hash.Append(parameter.cpp_type);
        hash.Append(&parameter.signature.offset, sizeof(parameter.signature.offset));
    }
    return hash.GetValue();
}

}  // namespace chrono_compute
