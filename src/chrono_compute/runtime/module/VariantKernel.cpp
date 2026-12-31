// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/module/VariantKernel.h"

#include <algorithm>
#include <cstddef>
#include <memory>
#include <utility>

#include "chrono_compute/runtime/module/LaunchRecording.h"

namespace chrono_compute {

namespace {

struct LaunchVariants {
    KernelVariant normal;
    KernelVariant deterministic;
};

constexpr LaunchVariants forward_variants = {KernelVariant::Normal, KernelVariant::Deterministic};
constexpr LaunchVariants backward_variants = {
    KernelVariant::Backward,
    KernelVariant::DeterministicBackward
};

std::vector<LaunchInput> ListInputs(const VariantLaunch& launch)
{
    std::vector<LaunchInput> inputs;
    for (size_t index = 0; index < launch.owners.size(); ++index)
    {
        const LaunchParameter& parameter = launch.code.signature[index];
        if (const std::optional<KernelArgument>& owner = launch.owners[index])
            inputs.push_back({index, parameter.name, parameter.kind, *owner});
    }
    return inputs;
}

void RequireLocalOwners(const VariantLaunch& launch, const Stream& stream)
{
    for (const std::optional<KernelArgument>& owner : launch.owners)
    {
        if (const std::optional<Device> device = owner ? owner->GetDevice() : std::nullopt)
            RequireSameDevice(stream.GetDevice(), *device);
    }
}

void ReplaceView(VariantLaunch& launch, size_t index, const std::vector<std::byte>& view)
{
    const size_t offset = launch.code.find(KernelVariant::Normal)->parameter_offsets[index];
    std::copy(view.begin(), view.end(), launch.block.begin() + offset);
}

DeterministicLaunch DescribeDeterministicLaunch(const VariantLaunch& launch, const KernelCode& code)
{
    DeterministicLaunch described = {code, launch.dim, launch.block, {}, 0};
    for (const LaunchInput& input : ListInputs(launch))
    {
        described.tracked_texture_count += CountTrackedTextures(input.argument);
        if (input.kind == ParameterKind::AppendArray)
            described.appends.push_back(
                {code.parameter_offsets[input.index], *input.argument.FindArray()}
            );
    }
    return described;
}

void RunVariant(const VariantLaunch& launch, const LaunchVariants& variants, const Stream& stream)
{
    const bool is_deterministic =
        stream.GetDevice().GetConfig().determinism == Determinism::RunToRun;
    const std::optional<KernelCode> deterministic =
        is_deterministic ? launch.code.find(variants.deterministic) : std::nullopt;
    if (deterministic)
        LaunchDeterministic(DescribeDeterministicLaunch(launch, *deterministic), stream);
    else
        Launch(*launch.code.find(variants.normal), launch.dim, launch.block.data(), stream);
}

std::optional<PlannedLaunch> PlanBackward(const VariantLaunch& launch, const Stream& stream)
{
    if (!IsTapeActive())
        return std::nullopt;

    const auto prepare_backward =
        [&launch](const std::vector<WatchedInput>& watched) -> BackwardLaunch {
        VariantLaunch backward = launch;
        for (const WatchedInput& input : watched)
            ReplaceView(backward, input.index, input.view);
        return [backward = std::move(backward)](const Stream& backward_stream) {
            RunVariant(backward, backward_variants, backward_stream);
        };
    };
    const auto relaunch =
        [launch](const std::vector<ReplacedArray>& replaced, const Stream& again) {
            VariantLaunch replacement = launch;
            for (const ReplacedArray& input : replaced)
            {
                ReplaceView(replacement, input.index, DescribeGradArrayView(input.array));
                replacement.owners[input.index] = KernelArgument(input.array);
            }
            Launch(replacement, again);
        };
    return PlanBackwardLaunch(
        {launch.code.find(KernelVariant::Normal)->name,
         launch.code.is_differentiable,
         ListInputs(launch),
         prepare_backward,
         relaunch},
        stream
    );
}

}  // namespace

VariantCode SpecializeVariants(
    const KernelVariants<GenericKernelCode>& variants,
    const LaunchParameter* signature,
    const std::vector<std::string>& type_arguments
)
{
    const KernelCode normal = SpecializeKernel(variants.normal, type_arguments);
    const auto shared_arguments = std::make_shared<const std::vector<std::string>>(type_arguments);
    const auto find =
        [normal, variants, shared_arguments](KernelVariant variant) -> std::optional<KernelCode> {
        if (variant == KernelVariant::Normal)
            return normal;
        const std::optional<GenericKernelCode> code = variants.Find(variant);
        return code ? std::optional<KernelCode>(SpecializeKernel(*code, *shared_arguments))
                    : std::nullopt;
    };
    return {find, signature, variants.backward.has_value()};
}

DeferredKernelCode DeferForwardVariant(
    const KernelVariants<GenericKernelCode>& variants,
    const std::vector<std::string>& type_arguments,
    const Device& device
)
{
    const bool is_deterministic = device.GetConfig().determinism == Determinism::RunToRun;
    const GenericKernelCode code =
        is_deterministic ? variants.deterministic.value_or(variants.normal) : variants.normal;
    return {code.name, [code, type_arguments] {
                return HeldKernelCode(SpecializeKernel(code, type_arguments));
            }};
}

void Launch(const VariantLaunch& launch, const Stream& stream)
{
    RequireLocalOwners(launch, stream);
    std::optional<PlannedLaunch> backward = PlanBackward(launch, stream);

    RunVariant(launch, forward_variants, stream);

    if (backward)
        RecordLaunch(std::move(*backward), stream);
}

}  // namespace chrono_compute
