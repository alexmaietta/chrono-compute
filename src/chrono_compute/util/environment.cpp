// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/util/environment.h"

#include <cstdlib>

#ifdef _WIN32
#include <windows.h>
#endif

#include <fmt/format.h>

#include "chrono_compute/util/error.h"

namespace chrono_compute::util {

std::string ReadEnvironmentVariable(const char* name) {
#ifdef _WIN32
    std::string value(GetEnvironmentVariableA(name, nullptr, 0), '\0');
    value.resize(GetEnvironmentVariableA(name, value.data(), DWORD(value.size())));
    return value;
#else
    const char* value = std::getenv(name); // NOLINT(concurrency-mt-unsafe)
    return value != nullptr ? value : "";
#endif
}

void ThrowUnknownChoice(const char* name, std::string_view value,
                        const std::vector<std::string>& names) {
    const bool several = names.size() > 1;
    const std::string alternatives =
        several ? Join({names.begin(), names.end() - 1}) + " or " + names.back() : Join(names);

    throw Error(fmt::format("{} is \"{}\"; it may be {}", name, value, alternatives));
}

} // namespace chrono_compute::util
