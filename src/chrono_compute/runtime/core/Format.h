// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <algorithm>
#include <cstddef>
#include <sstream>
#include <string>
#include <string_view>

namespace chrono_compute {

template <typename... Values>
std::string FormatText(std::string_view format, const Values&... values)
{
    constexpr std::string_view slot = "{}";
    std::ostringstream text;

    [[maybe_unused]] const auto write_next = [&](const auto& value) {
        const size_t position = std::min(format.find(slot), format.size());
        text << format.substr(0, position) << value;
        format.remove_prefix(std::min(position + slot.size(), format.size()));
    };
    (write_next(values), ...);

    text << format;
    return text.str();
}

}  // namespace chrono_compute
