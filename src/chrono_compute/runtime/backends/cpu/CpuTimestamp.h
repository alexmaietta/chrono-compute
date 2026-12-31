// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <optional>

#include "chrono_compute/runtime/backends/ITimestamp.h"

namespace chrono_compute {

class CpuTimestamp : public ITimestamp {
  public:
    uint64_t ReadNanoseconds() const override;
    void Record();

  private:
    std::optional<uint64_t> m_nanoseconds;
};

}  // namespace chrono_compute
