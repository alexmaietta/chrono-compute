// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/module/Launch.h"

#include <algorithm>
#include <cstring>
#include <limits>
#include <numeric>
#include <set>
#include <utility>

#include "chrono_compute/runtime/core/ContentHash.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "chrono_compute/runtime/module/LaunchRecording.h"
#include "chrono_compute/runtime/utils/AppendRecords.h"
#include "chrono_compute/runtime/utils/ScatterRecords.h"

namespace chrono_compute {

namespace {

std::vector<std::byte> DescribeArgument(
    const KernelParameter& parameter,
    const KernelArgument& argument
)
{
    const auto array = argument.FindArray();
    if (array && parameter.type.kind == ParameterKind::GradArray)
        return DescribeGradArrayView(*array);
    if (array && parameter.type.kind == ParameterKind::AppendArray)
        return DescribeAppendArrayView(*array);
    return argument.GetBytes();
}

KernelCode SpecializeTexturePaths(const KernelCode& code, uint32_t texture_paths)
{
    const bool takes_one_path =
        texture_paths == hardware_texture_paths || texture_paths == software_texture_paths;
    if (!takes_one_path)
        return code;

    ContentHash hash;
    hash.Append(&code.hash, sizeof(code.hash));
    hash.Append(&texture_paths, sizeof(texture_paths));

    KernelCode specialized = code;
    specialized.hash = hash.GetValue();
    specialized.texture_paths = texture_paths;
    return specialized;
}

uint32_t PredictTexturePaths(const Kernel& kernel, const Device& device)
{
    const uint32_t device_paths =
        device.SupportsHardwareTextures() ? hardware_texture_paths : software_texture_paths;
    uint32_t texture_paths = no_texture_paths;
    for (const KernelParameter& parameter : kernel.GetParameters())
    {
        switch (parameter.type.kind)
        {
        case ParameterKind::Texture1D:
        case ParameterKind::Texture2D:
        case ParameterKind::Texture3D:
        case ParameterKind::TextureCube:
            texture_paths |= device_paths;
            break;
        default:
            if (parameter.type.dtype.kind == ElementKind::Struct)
                texture_paths |= any_texture_paths;
        }
    }
    return texture_paths;
}

Kernel SpecializeKernel(const Kernel& kernel, const std::vector<KernelArgument>& arguments)
{
    std::vector<ParameterType> argument_types;
    for (const KernelArgument& argument : arguments)
        argument_types.push_back(argument.GetType());
    return kernel.Specialize(kernel.InferTypeArguments(argument_types));
}

void RequireMatchingArguments(
    const Kernel& kernel,
    const std::vector<KernelArgument>& arguments,
    const Stream& stream
)
{
    const std::vector<KernelParameter>& parameters = kernel.GetParameters();
    if (arguments.size() != parameters.size())
        throw ArgumentError(
            "{} takes {} arguments but was given {}",
            kernel.GetName(),
            parameters.size(),
            arguments.size()
        );

    for (size_t index = 0; index < parameters.size(); ++index)
    {
        const KernelParameter& parameter = parameters[index];
        const KernelArgument& argument = arguments[index];
        if (!parameter.type.Accepts(argument.GetType()))
            throw ArgumentError(
                "Parameter {} of {} takes {} but was given {}",
                parameter.name,
                kernel.GetName(),
                parameter.type.GetName(),
                argument.GetType().GetName()
            );

        const auto array = argument.FindArray();
        const bool lacks_count = parameter.type.kind == ParameterKind::AppendArray && array &&
                                 !array->get().IsAppendable();
        if (lacks_count)
            throw ArgumentError(
                "Parameter {} of {} takes {} and needs an appendable array",
                parameter.name,
                kernel.GetName(),
                parameter.type.GetName()
            );

        if (const std::optional<Device> device = argument.GetDevice())
            RequireSameDevice(stream.GetDevice(), *device);
    }
}

std::vector<std::byte> PackArguments(
    const Kernel& kernel,
    const std::vector<KernelArgument>& arguments
)
{
    std::vector<std::byte> block(kernel.GetCode().parameter_size);
    for (size_t index = 0; index < arguments.size(); ++index)
    {
        const KernelParameter& parameter = kernel.GetParameters()[index];
        const std::vector<std::byte> bytes = DescribeArgument(parameter, arguments[index]);
        std::memcpy(block.data() + parameter.offset, bytes.data(), bytes.size());
    }
    return block;
}

uint32_t CombineTexturePaths(const std::vector<KernelArgument>& arguments)
{
    uint32_t texture_paths = no_texture_paths;
    for (const KernelArgument& argument : arguments)
        texture_paths |= argument.GetTexturePaths();
    return texture_paths;
}

std::vector<LaunchInput> ListInputs(
    const Kernel& kernel,
    const std::vector<KernelArgument>& arguments
)
{
    std::vector<LaunchInput> inputs;
    for (size_t index = 0; index < arguments.size(); ++index)
    {
        const KernelParameter& parameter = kernel.GetParameters()[index];
        inputs.push_back({index, parameter.name, parameter.type.kind, arguments[index]});
    }
    return inputs;
}

std::vector<KernelArgument> ReplaceWatched(
    const Kernel& kernel,
    std::vector<KernelArgument> arguments,
    const std::vector<WatchedInput>& watched
)
{
    for (const WatchedInput& input : watched)
        arguments[input.index] = KernelArgument(
            kernel.GetParameters()[input.index].type, input.view.data(), input.view.size()
        );
    return arguments;
}

std::optional<PlannedLaunch> PlanBackward(
    const Kernel& kernel,
    const LaunchSize& dim,
    const std::vector<KernelArgument>& arguments,
    const Stream& stream
)
{
    if (!IsTapeActive())
        return std::nullopt;

    const auto prepare_backward = [&](const std::vector<WatchedInput>& watched) -> BackwardLaunch {
        return [backward = kernel.GetBackward(),
                dim,
                backward_arguments =
                    ReplaceWatched(kernel, arguments, watched)](const Stream& backward_stream) {
            Launch(backward, dim, backward_arguments, backward_stream);
        };
    };
    const auto relaunch =
        [kernel, dim, arguments](const std::vector<ReplacedArray>& replaced, const Stream& again) {
            std::vector<KernelArgument> replacements = arguments;
            for (const ReplacedArray& input : replaced)
                replacements[input.index] =
                    KernelArgument(input.array, arguments[input.index].GetResources());
            Launch(kernel, dim, replacements, again);
        };
    return PlanBackwardLaunch(
        {kernel.GetName(),
         kernel.IsDifferentiable(),
         ListInputs(kernel, arguments),
         prepare_backward,
         relaunch},
        stream
    );
}

std::array<uint64_t, 3> RoundUpToBlocks(
    const std::array<uint32_t, 3>& dim,
    const std::array<uint32_t, 3>& block_shape
)
{
    std::array<uint64_t, 3> extent = {};
    for (size_t axis = 0; axis < dim.size(); ++axis)
        extent[axis] =
            (uint64_t{dim[axis]} + block_shape[axis] - 1) / block_shape[axis] * block_shape[axis];
    return extent;
}

int32_t CountThreads(const std::array<uint64_t, 3>& extent)
{
    constexpr uint64_t largest_count = std::numeric_limits<int32_t>::max() - 1;
    uint64_t count = 1;
    for (const uint64_t threads : extent)
    {
        count *= threads;
        if (count > largest_count)
            throw ArgumentError("A deterministic launch runs at most {} threads", largest_count);
    }
    return static_cast<int32_t>(count);
}

bool DeclaresDoubles(const KernelCode& code)
{
    constexpr size_t header_words = 5;
    constexpr uint32_t capability_instruction = (2u << 16) | 17u;
    constexpr uint32_t double_capability = 10;

    for (size_t word = header_words; word + 1 < code.spirv_word_count; word += 2)
    {
        if (code.spirv[word] != capability_instruction)
            return false;
        if (code.spirv[word + 1] == double_capability)
            return true;
    }
    return false;
}

template <typename Value>
void PackValue(std::vector<std::byte>& block, size_t offset, const Value& value)
{
    std::memcpy(block.data() + offset, &value, sizeof(value));
}

std::vector<utils::AppendRecords> OpenAppends(
    DeterministicLaunch& launch,
    int32_t thread_count,
    const Stream& stream
)
{
    std::vector<utils::AppendRecords> opened;
    std::set<uint64_t> counts;
    for (const AppendTarget& target : launch.appends)
    {
        if (!counts.insert(target.array.GetCount()->GetPtr()).second)
            throw ArgumentError(
                "A deterministic launch of {} appends to each array through one parameter",
                launch.code.name
            );

        const utils::AppendRecords& records =
            opened.emplace_back(target.array, thread_count, stream);
        const size_t log_offset = offsetof(AppendArrayView<uint32_t>, log);
        PackValue(launch.block, target.offset + log_offset, records.GetLogAddress());
    }
    return opened;
}

std::optional<utils::ScatterRecords> OpenRecords(
    const DeterministicLaunch& launch,
    int32_t thread_count,
    const Stream& stream
)
{
    constexpr int32_t records_per_trilinear_sample = 2 * 8 * 4;
    if (!launch.code.uses_reports)
        return std::nullopt;

    const int32_t records_per_thread = stream.GetDevice().GetConfig().max_records_per_thread +
                                       records_per_trilinear_sample * launch.tracked_texture_count;
    return utils::ScatterRecords({thread_count, records_per_thread}, stream);
}

std::vector<AppendTarget> ListAppends(
    const Kernel& kernel,
    const std::vector<KernelArgument>& arguments
)
{
    std::vector<AppendTarget> appends;
    for (size_t index = 0; index < arguments.size(); ++index)
    {
        const KernelParameter& parameter = kernel.GetParameters()[index];
        const auto array = arguments[index].FindArray();
        if (array && parameter.type.kind == ParameterKind::AppendArray)
            appends.push_back({parameter.offset, *array});
    }
    return appends;
}

}  // namespace

int32_t CountTrackedTextures(const KernelArgument& argument)
{
    const std::vector<Texture> textures = argument.GetTextures();
    return static_cast<int32_t>(
        std::count_if(textures.begin(), textures.end(), [](const Texture& texture) {
            return texture.RequiresGrad();
        })
    );
}

void LaunchDeterministic(DeterministicLaunch launch, const Stream& stream)
{
    const KernelCode& code = launch.code;
    const std::array<uint64_t, 3> extent = RoundUpToBlocks(launch.dim, code.block_shape);
    const int32_t thread_count = CountThreads(extent);
    if (thread_count == 0)
        return;

    launch.block.resize(std::max(launch.block.size(), code.parameter_size));
    const std::vector<utils::AppendRecords> appends = OpenAppends(launch, thread_count, stream);
    const std::optional<utils::ScatterRecords> records = OpenRecords(launch, thread_count, stream);

    const size_t log_offset = code.parameter_offsets[code.parameter_count - 2];
    const size_t strides_offset = code.parameter_offsets[code.parameter_count - 1];
    PackValue(launch.block, log_offset, records ? records->GetLogAddress() : uint64_t{0});
    PackValue(
        launch.block,
        strides_offset,
        std::array<uint32_t, 2>{
            static_cast<uint32_t>(extent[0]), static_cast<uint32_t>(extent[0] * extent[1])
        }
    );

    Launch(code, launch.dim, launch.block.data(), stream);

    for (const utils::AppendRecords& items : appends)
        items.MoveToArray(code.hash, stream);
    if (records)
        records->AddToTargets(
            DeclaresDoubles(code) ? utils::ScatterPrecision::Double
                                  : utils::ScatterPrecision::Float,
            stream
        );
}

void LaunchInOrder(
    const Kernel& kernel,
    const LaunchSize& size,
    const std::vector<KernelArgument>& arguments,
    DispatchOrder order,
    const Stream& stream
)
{
    if (kernel.IsGeneric())
    {
        LaunchInOrder(SpecializeKernel(kernel, arguments), size, arguments, order, stream);
        return;
    }

    RequireMatchingArguments(kernel, arguments, stream);
    const LaunchSize dim = KeepCountForTape(size, stream);
    std::optional<PlannedLaunch> backward = PlanBackward(kernel, dim, arguments, stream);

    const std::vector<std::byte> block = PackArguments(kernel, arguments);
    const uint32_t texture_paths = CombineTexturePaths(arguments);
    const bool is_deterministic =
        stream.GetDevice().GetConfig().determinism == Determinism::RunToRun;
    const std::optional<Kernel> deterministic =
        is_deterministic ? kernel.FindDeterministicKernel() : std::nullopt;
    if (deterministic)
    {
        const int32_t tracked_texture_count = std::accumulate(
            arguments.begin(),
            arguments.end(),
            0,
            [](int32_t count, const KernelArgument& argument) {
                return count + CountTrackedTextures(argument);
            }
        );
        LaunchDeterministic(
            {SpecializeTexturePaths(deterministic->GetCode(), texture_paths),
             dim,
             block,
             ListAppends(kernel, arguments),
             tracked_texture_count},
            stream
        );
    }
    else
        Launch(
            SpecializeTexturePaths(kernel.GetCode(), texture_paths),
            dim,
            block.data(),
            stream,
            order
        );

    if (backward)
        RecordLaunch(std::move(*backward), stream);
}

LaunchSize LimitLaunch(const LaunchSize& largest, const Array<int32_t>& count)
{
    if (count.GetSize() == 0)
        throw ArgumentError("The count of a launch needs an array of one element, not none");
    return LaunchSize(largest, LaunchCount{count.GetBuffer(), count.GetOffset()});
}

LaunchSize KeepCountForTape(const LaunchSize& size, const Stream& stream)
{
    const std::optional<LaunchCount>& count = size.GetCount();
    if (!count || !IsTapeActive())
        return size;

    const Buffer kept(stream.GetDevice(), sizeof(int32_t));
    kept.CopyFrom(count->buffer, count->offset, 0, sizeof(int32_t), stream);
    return LaunchSize(size, LaunchCount{kept});
}

void Launch(
    const Kernel& kernel,
    const LaunchSize& dim,
    const std::vector<KernelArgument>& arguments,
    const Stream& stream
)
{
    LaunchInOrder(kernel, dim, arguments, DispatchOrder::AfterPrevious, stream);
}

void LaunchTogether(const std::vector<KernelLaunch>& launches, const Stream& stream)
{
    const bool needs_order =
        IsTapeActive() || stream.GetDevice().GetConfig().determinism == Determinism::RunToRun;

    DispatchOrder order = DispatchOrder::AfterPrevious;
    for (const KernelLaunch& launch : launches)
    {
        LaunchInOrder(launch.kernel, launch.dim, launch.arguments, order, stream);
        if (!launch.dim.IsEmpty() && !needs_order)
            order = DispatchOrder::WithPrevious;
    }
}

KernelLoad LoadKernels(const std::vector<Kernel>& kernels, const Device& device)
{
    const bool is_deterministic = device.GetConfig().determinism == Determinism::RunToRun;
    std::vector<KernelRequest> requests;
    for (const Kernel& kernel : kernels)
    {
        const std::optional<Kernel> deterministic =
            is_deterministic ? kernel.FindDeterministicKernel() : std::nullopt;
        const Kernel& chosen = deterministic ? *deterministic : kernel;
        const uint32_t texture_paths = PredictTexturePaths(kernel, device);
        requests.emplace_back(
            HeldKernelCode(SpecializeTexturePaths(chosen.GetCode(), texture_paths), chosen.m_module)
        );
    }
    return device.LoadKernels(requests);
}

}  // namespace chrono_compute
