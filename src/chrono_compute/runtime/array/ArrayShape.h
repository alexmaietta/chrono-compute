// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <cstdint>
#include <vector>

namespace chrono_compute {

size_t CountElements(const std::vector<int32_t>& shape);
std::vector<int32_t> DescribeContiguousStrides(
    const std::vector<int32_t>& shape,
    size_t element_size
);

}  // namespace chrono_compute
