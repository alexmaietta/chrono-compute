// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <memory>
#include <vector>

#include "chrono_compute/device/execution/access.h"
#include "chrono_compute/device_export.h"

namespace chrono_compute::device {

class BackendRecording;

class CHRONO_COMPUTE_DEVICE_API ExtensionCommand {
  public:
    ExtensionCommand() = default;
    ExtensionCommand(const ExtensionCommand&) = delete;
    ExtensionCommand& operator=(const ExtensionCommand&) = delete;
    virtual ~ExtensionCommand();

    virtual void Record(BackendRecording& recording) const = 0;
};

struct ExtensionCommandRecord {
    std::shared_ptr<const ExtensionCommand> command;
    std::vector<Access> accesses;
    Stages stages = Stages::None;
};

} // namespace chrono_compute::device
