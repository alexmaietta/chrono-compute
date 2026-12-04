// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <iterator>
#include <optional>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include "chrono_compute/util/text.h"
#include "chrono_compute/util_export.h"

namespace chrono_compute::util {

template <class T> struct Choice {
    std::string_view name;
    T value;
};

CHRONO_COMPUTE_UTIL_API std::string ReadEnvironmentVariable(const char* name);

[[noreturn]] CHRONO_COMPUTE_UTIL_API void
ThrowUnknownChoice(const char* name, std::string_view value, const std::vector<std::string>& names);

template <class Choices>
auto ReadEnvironmentChoice(const char* name, const Choices& choices)
    -> std::optional<std::decay_t<decltype(std::begin(choices)->value)>> {
    const std::string value = Lowercase(ReadEnvironmentVariable(name));
    if (value.empty()) {
        return std::nullopt;
    }

    std::vector<std::string> names;
    for (const auto& choice : choices) {
        if (Lowercase(choice.name) == value) {
            return choice.value;
        }
        names.emplace_back(choice.name);
    }
    ThrowUnknownChoice(name, value, names);
}

} // namespace chrono_compute::util
