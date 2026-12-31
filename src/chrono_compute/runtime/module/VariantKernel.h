// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <tuple>
#include <type_traits>
#include <utility>
#include <vector>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "chrono_compute/runtime/module/Launch.h"
#include "chrono_compute/runtime/module/SpatialStructure.h"
#include "chrono_compute/runtime/module/Specialize.h"
#include "chrono_compute/runtime/texture/Texture.h"
#include "chrono_compute/runtime/types/KernelParameter.h"

namespace chrono_compute {

template <typename Address>
class StructureReference {
  public:
    StructureReference(const Address& address)
        : m_address(address)
    {
    }

    template <typename T, std::enable_if_t<is_spatial_structure<T>, int> = 0>
    StructureReference(const T& structure)
        : m_address(FindAddress(structure)),
          m_structure(structure)
    {
    }

    operator Address() const
    {
        return m_address;
    }

    const std::optional<SpatialStructure>& GetStructure() const
    {
        return m_structure;
    }

  private:
    template <typename T>
    static Address FindAddress(const T& structure)
    {
        if constexpr (std::is_same_v<Address, uint64_t>)
            return structure.GetId();
        else
            return structure;
    }

    Address m_address;
    std::optional<SpatialStructure> m_structure;
};

template <typename T>
inline constexpr bool is_structure_reference = false;

template <typename Address>
inline constexpr bool is_structure_reference<StructureReference<Address>> = true;

template <typename Parameter>
struct LaunchArgumentType {
    using Type = Parameter;
};

template <typename T, int N>
struct LaunchArgumentType<ArrayView<T, N>> {
    using Type = Array<T, N>;
};

template <typename T, int N>
struct LaunchArgumentType<GradArrayView<T, N>> {
    using Type = Array<T, N>;
};

template <typename T>
struct LaunchArgumentType<AppendArrayView<T>> {
    using Type = Array<T>;
};

template <>
struct LaunchArgumentType<uint64_t> {
    using Type = StructureReference<uint64_t>;
};

template <typename T>
struct LaunchArgumentType<DevicePointer<T>> {
    using Type = StructureReference<DevicePointer<T>>;
};

template <>
struct LaunchArgumentType<Texture1DView> {
    using Type = Texture1D;
};

template <>
struct LaunchArgumentType<Texture2DView> {
    using Type = Texture2D;
};

template <>
struct LaunchArgumentType<Texture3DView> {
    using Type = Texture3D;
};

template <>
struct LaunchArgumentType<TextureCubeView> {
    using Type = TextureCube;
};

template <typename Parameter>
using LaunchArgument = typename LaunchArgumentType<Parameter>::Type;

template <typename T, size_t N>
struct LaunchArgumentType<T[N]> {
    using Type = LaunchArgument<T>[N];
};

template <typename View>
struct StructArguments;

template <typename T>
inline constexpr bool is_struct_arguments = false;

template <typename View>
inline constexpr bool is_struct_arguments<StructArguments<View>> = true;

template <typename Field, typename Argument>
void AssignField(Field& field, const Argument& argument)
{
    if constexpr (std::is_array_v<Field>)
    {
        for (size_t index = 0; index < std::extent_v<Field>; ++index)
            AssignField(field[index], argument[index]);
    }
    else
        field = argument;
}

template <typename Parameter>
class HoldingArgument {
  public:
    using Value = LaunchArgument<Parameter>;

    HoldingArgument(const Value& value, std::vector<HeldResource> resources = {})
        : m_value(value),
          m_resources(std::move(resources))
    {
    }

    template <typename T, std::enable_if_t<is_spatial_structure<T>, int> = 0>
    HoldingArgument(const T& structure)
        : m_value(structure)
    {
    }

    template <typename T, std::enable_if_t<std::is_same_v<Parameter, DevicePointer<T>>, int> = 0>
    HoldingArgument(const Array<T>& array)
        : m_value(array.GetPtr()),
          m_resources{static_cast<const AnyArray&>(array)}
    {
    }

    operator Parameter() const
    {
        return m_value;
    }

    KernelArgument GetOwner() const
    {
        if constexpr (is_structure_reference<Value>)
        {
            const std::optional<SpatialStructure>& structure = m_value.GetStructure();
            return structure ? KernelArgument(*structure)
                             : KernelArgument(static_cast<Parameter>(m_value), m_resources);
        }
        else
            return KernelArgument(m_value, m_resources);
    }

  private:
    Value m_value;
    std::vector<HeldResource> m_resources;
};

template <typename T>
inline constexpr bool is_holding_argument = false;

template <typename Parameter>
inline constexpr bool is_holding_argument<HoldingArgument<Parameter>> = true;

struct LaunchParameter {
    const char* name;
    ParameterKind kind;
};

enum class KernelVariant { Normal, Backward, Deterministic, DeterministicBackward };

template <typename Code>
struct KernelVariants {
    Code normal;
    std::optional<Code> backward;
    std::optional<Code> deterministic;
    std::optional<Code> deterministic_backward;

    std::optional<Code> Find(KernelVariant variant) const
    {
        switch (variant)
        {
        case KernelVariant::Backward:
            return backward;
        case KernelVariant::Deterministic:
            return deterministic;
        case KernelVariant::DeterministicBackward:
            return deterministic_backward;
        case KernelVariant::Normal:
            break;
        }
        return normal;
    }
};

struct VariantCode {
    std::function<std::optional<KernelCode>(KernelVariant)> find;
    const LaunchParameter* signature;
    bool is_differentiable;
};

template <typename Arguments, typename Parameters>
struct VariantKernel {
    KernelVariants<KernelCode> variants;
    const LaunchParameter* signature;
};

template <typename Arguments, typename Parameters>
struct GenericVariantKernel {
    KernelVariants<GenericKernelCode> variants;
    const LaunchParameter* signature;
};

template <typename Arguments, typename Parameters>
struct SpecializedVariantKernel {
    VariantCode code;
};

VariantCode SpecializeVariants(
    const KernelVariants<GenericKernelCode>& variants,
    const LaunchParameter* signature,
    const std::vector<std::string>& type_arguments
);

template <typename Arguments, typename Parameters>
SpecializedVariantKernel<Arguments, Parameters> Specialize(
    const GenericVariantKernel<Arguments, Parameters>& kernel,
    const std::vector<std::string>& type_arguments
)
{
    return {SpecializeVariants(kernel.variants, kernel.signature, type_arguments)};
}

DeferredKernelCode DeferForwardVariant(
    const KernelVariants<GenericKernelCode>& variants,
    const std::vector<std::string>& type_arguments,
    const Device& device
);

template <typename Arguments, typename Parameters>
DeferredKernelCode DeferSpecialization(
    const GenericVariantKernel<Arguments, Parameters>& kernel,
    const std::vector<std::string>& type_arguments,
    const Device& device
)
{
    return DeferForwardVariant(kernel.variants, type_arguments, device);
}

template <typename View>
KernelArgument DescribeStruct(const StructArguments<View>& argument);

template <typename T>
std::optional<KernelArgument> FindOwner(const T& argument)
{
    if constexpr (is_structure_reference<T>)
    {
        const std::optional<SpatialStructure>& structure = argument.GetStructure();
        return structure ? std::optional<KernelArgument>(*structure) : std::nullopt;
    }
    else if constexpr (is_holding_argument<T>)
        return argument.GetOwner();
    else if constexpr (is_struct_arguments<T>)
        return DescribeStruct(argument);
    else if constexpr (std::is_convertible_v<const T&, const AnyArray&> ||
                       std::is_base_of_v<Texture, T>)
        return KernelArgument(argument);
    else
        return std::nullopt;
}

template <typename Field>
void AppendResources(std::vector<HeldResource>& resources, const Field& field)
{
    if constexpr (std::is_array_v<Field>)
    {
        for (const auto& element : field)
            AppendResources(resources, element);
    }
    else if (const std::optional<KernelArgument> owner = FindOwner(field))
    {
        if (const auto structure = owner->FindStructure())
            resources.push_back(structure->get());
        else if (const auto array = owner->FindArray())
            resources.push_back(array->get());

        const std::vector<HeldResource>& held = owner->GetResources();
        resources.insert(resources.end(), held.begin(), held.end());
    }
}

template <typename View>
KernelArgument DescribeStruct(const StructArguments<View>& argument)
{
    std::vector<HeldResource> resources;
    std::apply(
        [&resources](const auto&... field) { (AppendResources(resources, field), ...); },
        argument.Tie()
    );
    return KernelArgument(static_cast<View>(argument), std::move(resources));
}

template <typename T, int N>
template <typename View, std::enable_if_t<std::is_same_v<View, T>, int>>
Array<T, N>::Array(const std::vector<StructArguments<View>>& values, const Stream& stream)
    : Array(std::vector<T>(values.begin(), values.end()), stream)
{
    std::vector<HeldResource> resources;
    for (const StructArguments<View>& value : values)
        AppendResources(resources, value);
    m_array = m_array.WithHeldResources(std::move(resources));
}

struct VariantLaunch {
    VariantCode code;
    LaunchSize dim;
    std::vector<std::byte> block;
    std::vector<std::optional<KernelArgument>> owners;
};

void Launch(const VariantLaunch& launch, const Stream& stream);

template <typename Parameters, typename Arguments>
void LaunchWithOwners(
    VariantCode code,
    const LaunchSize& dim,
    const Arguments& arguments,
    const Stream& stream
)
{
    const auto fields = arguments.Tie();
    const Parameters parameters =
        std::apply([](const auto&... field) { return Parameters{field...}; }, fields);
    const auto list_owners = [](const auto&... field) {
        return std::vector<std::optional<KernelArgument>>{FindOwner(field)...};
    };
    const std::byte* const first = reinterpret_cast<const std::byte*>(&parameters);
    Launch(
        {std::move(code),
         KeepCountForTape(dim, stream),
         {first, first + sizeof(parameters)},
         std::apply(list_owners, fields)},
        stream
    );
}

template <typename Arguments, typename Parameters>
void Launch(
    const VariantKernel<Arguments, Parameters>& kernel,
    const LaunchSize& dim,
    const Arguments& arguments,
    const Stream& stream
)
{
    const auto find = [variants = kernel.variants](KernelVariant variant) {
        return variants.Find(variant);
    };
    const bool is_differentiable = kernel.variants.backward.has_value();
    LaunchWithOwners<Parameters>(
        {find, kernel.signature, is_differentiable}, dim, arguments, stream
    );
}

template <typename Arguments, typename Parameters>
void Launch(
    const SpecializedVariantKernel<Arguments, Parameters>& kernel,
    const LaunchSize& dim,
    const Arguments& arguments,
    const Stream& stream
)
{
    LaunchWithOwners<Parameters>(kernel.code, dim, arguments, stream);
}

}  // namespace chrono_compute
