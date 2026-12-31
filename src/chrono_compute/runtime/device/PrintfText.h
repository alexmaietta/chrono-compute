// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <string>
#include <vector>

namespace chrono_compute {

std::string FormatPrintf(const std::string& format, const std::vector<uint32_t>& argument_words);

}  // namespace chrono_compute
