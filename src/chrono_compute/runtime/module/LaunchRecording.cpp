// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/module/LaunchRecording.h"

#include <cstring>
#include <utility>
#include <variant>

#include "chrono_compute/runtime/array/GradArrayView.h"
#include "chrono_compute/runtime/array/OverwriteRecord.h"
#include "chrono_compute/runtime/array/tape/Tape.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/core/Format.h"

namespace chrono_compute {

namespace {

struct RecordedStructure {
    std::string name;
    SpatialStructure structure;
    StructureVersion version;
};

std::vector<AnyArray> ListGrads(const SpatialStructure& structure)
{
    std::vector<AnyArray> grads;
    for (const AnyArray& array : ListGradArrays(structure))
        grads.push_back(*array.GetGrad());
    return grads;
}

std::vector<AnyArray> ListGrads(const HeldResource& resource)
{
    if (const SpatialStructure* structure = std::get_if<SpatialStructure>(&resource))
        return ListGrads(*structure);

    const AnyArray* const array = std::get_if<AnyArray>(&resource);
    const std::optional<AnyArray> grad =
        array ? array->GetGrad() : std::get<Texture>(resource).GetGradTexels();
    return grad ? std::vector<AnyArray>{*grad} : std::vector<AnyArray>();
}

std::vector<AnyArray> ListGrads(const KernelArgument& argument)
{
    if (const auto structure = argument.FindStructure())
        return ListGrads(structure->get());

    std::vector<AnyArray> grads;
    if (const auto array = argument.FindArray(); array && array->get().RequiresGrad())
        grads.push_back(*array->get().GetGrad());

    for (const HeldResource& resource : argument.ListReachableResources())
    {
        const std::vector<AnyArray> held = ListGrads(resource);
        grads.insert(grads.end(), held.begin(), held.end());
    }
    return grads;
}

std::vector<SpatialStructure> ListStructures(const KernelArgument& argument)
{
    if (const auto structure = argument.FindStructure())
        return {structure->get()};

    std::vector<SpatialStructure> structures;
    for (const HeldResource& resource : argument.ListReachableResources())
    {
        if (const SpatialStructure* structure = std::get_if<SpatialStructure>(&resource))
            structures.push_back(*structure);
    }
    return structures;
}

std::vector<AnyArray> ListHeldArrays(const KernelArgument& argument)
{
    std::vector<AnyArray> arrays;
    for (const SpatialStructure& structure : ListStructures(argument))
    {
        const std::vector<AnyArray> inside = structure.ListContents().arrays;
        arrays.insert(arrays.end(), inside.begin(), inside.end());
    }
    for (const HeldResource& resource : argument.ListReachableResources())
    {
        if (const AnyArray* array = std::get_if<AnyArray>(&resource))
            arrays.push_back(*array);
    }
    return arrays;
}

void RequireRecordable(const RecordableLaunch& launch, const LaunchInput& input)
{
    if (!launch.is_differentiable)
        throw ArgumentError(
            "A tape cannot record {}, mark it [Differentiable] or give {} an argument without a "
            "gradient",
            launch.kernel,
            input.parameter
        );

    const auto array = input.argument.FindArray();
    const bool loses_gradient =
        array && array->get().RequiresGrad() && input.kind != ParameterKind::GradArray;
    if (!loses_gradient)
        return;

    ParameterType type = input.argument.GetType();
    type.kind = input.kind;
    throw ArgumentError(
        "Parameter {} of {} takes {} and would lose the gradient of its array, declare it "
        "GradArrayView or detach the array",
        input.parameter,
        launch.kernel,
        type.GetName()
    );
}

std::vector<AnyArray> ListGrads(const RecordableLaunch& launch)
{
    std::vector<AnyArray> grads;
    for (const LaunchInput& input : launch.inputs)
    {
        const std::vector<AnyArray> carried = ListGrads(input.argument);
        if (carried.empty())
            continue;

        RequireRecordable(launch, input);
        grads.insert(grads.end(), carried.begin(), carried.end());
    }
    return grads;
}

std::vector<RecordedStructure> RecordStructures(const RecordableLaunch& launch)
{
    std::vector<RecordedStructure> structures;
    for (const LaunchInput& input : launch.inputs)
    {
        for (const SpatialStructure& structure : ListStructures(input.argument))
            structures.push_back(
                {FormatText("{} of {}", input.parameter, launch.kernel),
                 structure,
                 GetVersion(structure)}
            );
    }
    return structures;
}

void RequireUnchangedStructures(const std::vector<RecordedStructure>& structures)
{
    for (const RecordedStructure& recorded : structures)
    {
        if (!(GetVersion(recorded.structure) == recorded.version))
            throw OverwriteError(
                "The structure given to {} was refitted, rebuilt or given new arrays after the "
                "tape recorded the launch, so its gradients would be wrong. Give each step its own "
                "structure",
                recorded.name
            );
    }
}

std::vector<std::byte> DescribeWatchedView(const KernelArgument& argument, uint64_t record)
{
    std::vector<std::byte> view = argument.GetBytes();
    const size_t values_size = view.size();
    view.resize(2 * values_size);

    const AnyArray& array = argument.FindArray()->get();
    const int32_t extent = array.RequiresGrad() ? watched_extent : watched_gradless_extent;
    const uint64_t address = array.RetainsGrad() ? record | retained_grad_tag : record;

    std::byte* const grads = view.data() + values_size;
    std::memcpy(grads, &address, sizeof(address));
    std::memcpy(grads + sizeof(address), &extent, sizeof(extent));
    return view;
}

struct LaunchWatch {
    std::vector<WatchedInput> parameters;
    std::vector<OverwriteCheck> parameter_checks;
    std::vector<OverwriteCheck> held_checks;
};

LaunchWatch WatchInputs(const RecordableLaunch& launch, const Stream& stream)
{
    LaunchWatch watch;
    if (!ChecksOverwrites())
        return watch;

    for (const LaunchInput& input : launch.inputs)
    {
        const std::string name = FormatText("{} of {}", input.parameter, launch.kernel);
        for (const AnyArray& array : ListHeldArrays(input.argument))
            watch.held_checks.emplace_back(array, "an array inside " + name, stream);

        if (input.kind == ParameterKind::GradArray && input.argument.FindArray())
        {
            const OverwriteCheck& check = watch.parameter_checks.emplace_back(
                input.argument.FindArray()->get(), name, stream
            );
            watch.parameters.push_back(
                {input.index, DescribeWatchedView(input.argument, check.GetRecord())}
            );
        }
    }
    return watch;
}

RecordedLaunch DescribeRecordedLaunch(const RecordableLaunch& launch)
{
    std::vector<size_t> indices;
    std::vector<AnyArray> arrays;
    for (const LaunchInput& input : launch.inputs)
    {
        const auto array = input.argument.FindArray();
        if (!array || !array->get().RequiresGrad())
            continue;

        indices.push_back(input.index);
        arrays.push_back(*array);
    }

    const auto relaunch = [indices, launch_again = launch.relaunch](
                              const std::vector<AnyArray>& replacements, const Stream& stream
                          ) {
        std::vector<ReplacedArray> replaced;
        for (size_t slot = 0; slot < indices.size(); ++slot)
            replaced.push_back({indices[slot], replacements[slot]});
        launch_again(replaced, stream);
    };
    return {launch.kernel, std::move(arrays), relaunch};
}

}  // namespace

std::optional<PlannedLaunch> PlanBackwardLaunch(
    const RecordableLaunch& launch,
    const Stream& stream
)
{
    std::vector<AnyArray> grads = ListGrads(launch);
    if (grads.empty())
        return std::nullopt;

    LaunchWatch watch = WatchInputs(launch, stream);
    std::vector<OverwriteCheck> checks = std::move(watch.parameter_checks);
    checks.insert(checks.end(), watch.held_checks.begin(), watch.held_checks.end());

    std::vector<RecordedStructure> structures = RecordStructures(launch);
    BackwardLaunch launch_backward = launch.prepare_backward(watch.parameters);
    auto play_backward = [structures = std::move(structures),
                          held_checks = watch.held_checks,
                          launch_backward =
                              std::move(launch_backward)](const Stream& backward_stream) {
        RequireUnchangedStructures(structures);
        for (const OverwriteCheck& check : held_checks)
            check.CompareEveryElement(backward_stream);
        launch_backward(backward_stream);
    };
    return PlannedLaunch{
        {stream,
         std::move(grads),
         std::move(play_backward),
         std::move(checks),
         DescribeRecordedLaunch(launch)},
        std::move(watch.held_checks)
    };
}

void RecordLaunch(PlannedLaunch launch, const Stream& stream)
{
    for (const OverwriteCheck& check : launch.held_checks)
        check.CaptureValues(stream);
    RecordStep(std::move(launch.step));
}

}  // namespace chrono_compute
