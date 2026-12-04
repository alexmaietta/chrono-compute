// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <variant>
#include <vector>

#include "chrono_compute/device/execution/launch.h"
#include "chrono_compute/device/memory/allocation.h"

namespace chrono_compute::device {

namespace backends {
class BackendKernel;
} // namespace backends

struct Location {
    std::shared_ptr<const Allocation> allocation;
    uint64_t offset = 0;
};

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
    std::shared_ptr<const backends::BackendKernel> kernel;
    Groups groups;
    std::vector<std::byte> params;
    std::vector<std::shared_ptr<const Allocation>> retained;
};

struct BarrierCommand {};

using Command = std::variant<CopyCommand, FillCommand, LaunchCommand, BarrierCommand>;

using CommandList = std::vector<Command>;

} // namespace chrono_compute::device
