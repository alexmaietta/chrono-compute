// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>

namespace chrono_compute {

class ITimestamp {
  public:
    virtual ~ITimestamp() = default;

    virtual uint64_t ReadNanoseconds() const = 0;
};

}  // namespace chrono_compute
