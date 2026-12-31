// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "chrono_compute/runtime/array/tape/TapeRecording.h"
#include "chrono_compute/runtime/module/Launch.h"

namespace chrono_compute {

struct LaunchInput {
    size_t index;
    std::string_view parameter;
    ParameterKind kind;
    const KernelArgument& argument;
};

struct WatchedInput {
    size_t index;
    std::vector<std::byte> view;
};

struct ReplacedArray {
    size_t index;
    AnyArray array;
};

using BackwardLaunch = std::function<void(const Stream&)>;

struct RecordableLaunch {
    std::string kernel;
    bool is_differentiable;
    std::vector<LaunchInput> inputs;
    std::function<BackwardLaunch(const std::vector<WatchedInput>&)> prepare_backward;
    std::function<void(const std::vector<ReplacedArray>&, const Stream&)> relaunch;
};

struct PlannedLaunch {
    TapeStep step;
    std::vector<OverwriteCheck> held_checks;
};

struct AppendTarget {
    size_t offset;
    AnyArray array;
};

struct DeterministicLaunch {
    KernelCode code;
    LaunchSize dim;
    std::vector<std::byte> block;
    std::vector<AppendTarget> appends;
    int32_t tracked_texture_count;
};

void LaunchInOrder(
    const Kernel& kernel,
    const LaunchSize& size,
    const std::vector<KernelArgument>& arguments,
    DispatchOrder order,
    const Stream& stream
);
void LaunchDeterministic(DeterministicLaunch launch, const Stream& stream);
int32_t CountTrackedTextures(const KernelArgument& argument);
std::vector<std::byte> DescribeGradArrayView(const AnyArray& array);
std::vector<std::byte> DescribeAppendArrayView(const AnyArray& array);
std::optional<PlannedLaunch> PlanBackwardLaunch(
    const RecordableLaunch& launch,
    const Stream& stream
);
void RecordLaunch(PlannedLaunch launch, const Stream& stream);

}  // namespace chrono_compute
