// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>

namespace chrono_compute {

class IStorageTexture {
  public:
    virtual ~IStorageTexture() = default;

    virtual uint64_t GetFirstLevelHandle() const = 0;
};

}  // namespace chrono_compute
