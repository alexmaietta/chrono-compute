// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <variant>
#include <vector>

#include "chrono_compute/device/execution/access.h"
#include "chrono_compute/device/execution/launch.h"
#include "chrono_compute/device/memory/allocation.h"
#include "chrono_compute/device/memory/resource.h"

namespace chrono_compute::device {

namespace backends {
class BackendKernel;
} // namespace backends

struct CopyCommand {
    Location destination;
    Location source;
    uint64_t bytes = 0;
};

struct FillCommand {
    Location destination;
    uint64_t bytes = 0;
    uint32_t value = 0;
};

struct LaunchCommand {
    std::reference_wrapper<const backends::BackendKernel> kernel;
    Groups groups;
    std::vector<std::byte> params;
};

struct BarrierCommand {
    Stages before = Stages::None;
    Stages after = Stages::None;
};

struct RecordedGraph;

struct GraphCommand {
    std::reference_wrapper<const RecordedGraph> graph;
};

using Command = std::variant<CopyCommand, FillCommand, LaunchCommand, BarrierCommand, GraphCommand>;

using CommandList = std::vector<Command>;

struct RecordedGraph : Resource {
    CommandList commands;
};

} // namespace chrono_compute::device
