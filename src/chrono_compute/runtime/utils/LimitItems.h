// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>

#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/utils/ItemCount.h"
#include "chrono_compute/runtime/utils/kernels/ItemLimit.h"

namespace chrono_compute::utils {

ItemLimit LimitItems(const std::optional<ItemCount>& count, size_t available, const Stream& stream);
int32_t ReadItemCount(const ItemLimit& limit);

}  // namespace chrono_compute::utils
