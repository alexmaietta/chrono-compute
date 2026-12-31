// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <optional>

#include "chrono_compute/runtime/types/DataType.h"
#include "chrono_compute/runtime/utils/kernels/SortKeyKind.h"

namespace chrono_compute::utils {

inline std::optional<SortKeyKind> FindKeyKind(const DataType& dtype)
{
    if (dtype == dtype_for<uint32_t> || dtype == dtype_for<uint64_t>)
        return SortKeyKind::Unsigned;
    if (dtype == dtype_for<int32_t> || dtype == dtype_for<int64_t>)
        return SortKeyKind::Signed;
    if (dtype == dtype_for<float> || dtype == dtype_for<double>)
        return SortKeyKind::Float;
    return std::nullopt;
}

}  // namespace chrono_compute::utils
