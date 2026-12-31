// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "chrono_compute/runtime/array/AnyArray.h"
#include "chrono_compute/runtime/utils/ItemCount.h"

namespace chrono_compute::utils {

void Select(
    const AnyArray& values,
    const AnyArray& flags,
    const AnyArray& selected,
    const AnyArray& selected_count,
    const Stream& stream,
    const std::optional<ItemCount>& value_count = std::nullopt
);

int32_t Select(
    const AnyArray& values,
    const AnyArray& flags,
    const AnyArray& selected,
    const Stream& stream,
    const std::optional<ItemCount>& value_count = std::nullopt
);

void Select(
    const std::vector<AnyArray>& values,
    const AnyArray& flags,
    const std::vector<AnyArray>& selected,
    const AnyArray& selected_count,
    const Stream& stream,
    const std::optional<ItemCount>& value_count = std::nullopt
);

std::vector<AnyArray> Select(
    const std::vector<AnyArray>& values,
    const AnyArray& flags,
    const Stream& stream,
    const std::optional<ItemCount>& value_count = std::nullopt
);

void SelectIndices(
    const AnyArray& flags,
    const AnyArray& indices,
    const AnyArray& selected_count,
    const Stream& stream,
    const std::optional<ItemCount>& flag_count = std::nullopt
);

int32_t SelectIndices(
    const AnyArray& flags,
    const AnyArray& indices,
    const Stream& stream,
    const std::optional<ItemCount>& flag_count = std::nullopt
);

void Partition(
    const AnyArray& values,
    const AnyArray& flags,
    const AnyArray& partitioned,
    const AnyArray& selected_count,
    const Stream& stream,
    const std::optional<ItemCount>& value_count = std::nullopt
);

int32_t Partition(
    const AnyArray& values,
    const AnyArray& flags,
    const AnyArray& partitioned,
    const Stream& stream,
    const std::optional<ItemCount>& value_count = std::nullopt
);

}  // namespace chrono_compute::utils
