// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <optional>
#include <vector>

#include "chrono_compute/runtime/array/AnyArray.h"

namespace chrono_compute::utils {

enum class NodeColoringAlgorithm { Mcs, Greedy };

int32_t ColorNodes(
    const AnyArray& edges,
    const AnyArray& node_colors,
    const Stream& stream,
    NodeColoringAlgorithm algorithm = NodeColoringAlgorithm::Mcs
);

float BalanceNodeColors(
    const AnyArray& edges,
    const AnyArray& node_colors,
    int32_t color_count,
    float target_max_min_ratio,
    const Stream& stream,
    std::optional<int32_t> max_iterations = std::nullopt
);

std::vector<AnyArray> GroupNodesByColor(
    const AnyArray& node_colors,
    int32_t color_count,
    const Stream& stream
);

}  // namespace chrono_compute::utils
