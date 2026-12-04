// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "chrono_compute/device/backends/backend.h"
#include "chrono_compute/device/execution/launch.h"
#include "chrono_compute/device/programs/entry_point.h"

namespace chrono_compute::device::backends::cpu {

class CpuKernel final : public BackendKernel {
  public:
    CpuKernel(HostKernel host, Size3 groupSize);

    void Run(const Groups& groups, void* params) const;

  private:
    void RunRange(const GroupRange& range, void* params) const;

    HostKernel m_host;
    Size3 m_groupSize;
};

} // namespace chrono_compute::device::backends::cpu
