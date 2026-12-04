// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <vector>

#include "chrono_compute/util/span.h"
#include "chrono_compute/util_export.h"

namespace chrono_compute::util {

class CHRONO_COMPUTE_UTIL_API Message {
  public:
    Message() = default;

    explicit Message(std::vector<std::byte> bytes);

    Span<const std::byte> Bytes() const;

    const std::vector<intptr_t>& Handles() const;

    Message& Attach(std::vector<intptr_t> handles);

    Message& Adopt(std::vector<intptr_t> handles);

  private:
    std::shared_ptr<const std::vector<std::byte>> m_bytes;
    std::shared_ptr<const std::vector<intptr_t>> m_handles;
};

} // namespace chrono_compute::util
