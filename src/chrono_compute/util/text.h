// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstdint>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "chrono_compute/util_export.h"

namespace chrono_compute::util {

CHRONO_COMPUTE_UTIL_API std::string FormatCount(uint64_t count, std::string_view noun);

CHRONO_COMPUTE_UTIL_API std::string Lowercase(std::string_view text);

CHRONO_COMPUTE_UTIL_API std::string Join(const std::vector<std::string>& parts,
                                         std::string_view separator = ", ");

CHRONO_COMPUTE_UTIL_API std::vector<std::string_view> Split(std::string_view text, char separator);

CHRONO_COMPUTE_UTIL_API std::pair<std::string_view, std::string_view>
SplitLast(std::string_view text, char separator);

CHRONO_COMPUTE_UTIL_API bool IsIdentifier(std::string_view text);

CHRONO_COMPUTE_UTIL_API std::string Digest(std::string_view bytes);

} // namespace chrono_compute::util
