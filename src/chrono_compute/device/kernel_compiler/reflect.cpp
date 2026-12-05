// SPDX-License-Identifier: BSD-3-Clause
#include "reflect.h"

#include <algorithm>
#include <string>
#include <utility>

#include <fmt/format.h>
#include <slang-com-ptr.h>

#include "chrono_compute/util/error.h"

namespace chrono_compute::device::kernel_compiler {
namespace {

constexpr int kAxes = 3;

std::string QualifiedName(slang::TypeReflection& type) {
    Slang::ComPtr<ISlangBlob> blob;
    type.getFullName(blob.writeRef());
    const std::string_view name(static_cast<const char*>(blob->getBufferPointer()),
                                blob->getBufferSize());

    std::string qualified = "::";
    for (const char character : name) {
        qualified += character == '.' ? std::string("::") : std::string(1, character);
    }
    return qualified;
}

void CollectPointers(slang::TypeLayoutReflection& type, size_t base,
                     std::vector<uint32_t>& offsets) {
    using Kind = slang::TypeReflection::Kind;
    switch (type.getKind()) {
        case Kind::Pointer:
            offsets.push_back(uint32_t(base));
            return;
        case Kind::Struct:
            for (unsigned i = 0; i < type.getFieldCount(); ++i) {
                slang::VariableLayoutReflection* field = type.getFieldByIndex(i);
                CollectPointers(*field->getTypeLayout(),
                                base + field->getOffset(slang::ParameterCategory::Uniform),
                                offsets);
            }
            return;
        case Kind::Array: {
            const size_t stride = type.getElementStride(SLANG_PARAMETER_CATEGORY_UNIFORM);
            for (size_t i = 0; i < type.getElementCount(); ++i) {
                CollectPointers(*type.getElementTypeLayout(), base + i * stride, offsets);
            }
            return;
        }
        default:
            return;
    }
}

ParamsLayout DescribeLayout(slang::TypeLayoutReflection& type) {
    const size_t size = type.getSize(slang::ParameterCategory::Uniform);
    const size_t alignment =
        std::max<size_t>(type.getAlignment(slang::ParameterCategory::Uniform), 1);

    ParamsLayout layout;
    layout.bytes = (size + alignment - 1) / alignment * alignment;
    for (unsigned i = 0; i < type.getFieldCount(); ++i) {
        slang::VariableLayoutReflection* field = type.getFieldByIndex(i);
        layout.fields.push_back(
            {field->getName(), uint32_t(field->getOffset(slang::ParameterCategory::Uniform))});
    }
    CollectPointers(type, 0, layout.pointerOffsets);
    return layout;
}

std::optional<ReflectedParams> ReflectParams(slang::TypeLayoutReflection& type) {
    using Kind = slang::TypeReflection::Kind;
    if (type.getKind() == Kind::Struct) {
        return ReflectedParams{QualifiedName(*type.getType()), DescribeLayout(type),
                               ParamsPassing::ByValue};
    }

    slang::TypeLayoutReflection* pointee =
        type.getKind() == Kind::Pointer ? type.getElementTypeLayout() : nullptr;
    if (pointee == nullptr || pointee->getKind() != Kind::Struct) {
        return std::nullopt;
    }
    return ReflectedParams{QualifiedName(*pointee->getType()), DescribeLayout(*pointee),
                           ParamsPassing::ByAddress};
}

std::optional<ReflectedParams> FindParams(slang::EntryPointReflection& entry) {
    std::optional<ReflectedParams> found;
    for (unsigned i = 0; i < entry.getParameterCount(); ++i) {
        slang::VariableLayoutReflection* parameter = entry.getParameterByIndex(i);
        const bool isUniform = parameter->getSemanticName() == nullptr &&
                               parameter->getCategory() == slang::ParameterCategory::Uniform;
        std::optional<ReflectedParams> params =
            isUniform ? ReflectParams(*parameter->getTypeLayout()) : std::nullopt;
        if (!params) {
            continue;
        }
        if (found) {
            throw util::Error(fmt::format("{} takes more than one uniform struct, but kernels "
                                          "take a single params struct",
                                          entry.getName()));
        }
        found = std::move(params);
    }
    return found;
}

Size3 ReadGroupSize(slang::EntryPointReflection& entry) {
    SlangUInt sizes[kAxes] = {1, 1, 1};
    entry.getComputeThreadGroupSize(kAxes, sizes);
    return {uint32_t(sizes[0]), uint32_t(sizes[1]), uint32_t(sizes[2])};
}

} // namespace

std::vector<ReflectedEntry> ReflectEntries(slang::ProgramLayout& layout) {
    std::vector<ReflectedEntry> entries;
    for (SlangUInt i = 0; i < layout.getEntryPointCount(); ++i) {
        slang::EntryPointReflection* entry = layout.getEntryPointByIndex(i);
        entries.push_back({entry->getName(), ReadGroupSize(*entry), FindParams(*entry)});
    }
    return entries;
}

} // namespace chrono_compute::device::kernel_compiler
