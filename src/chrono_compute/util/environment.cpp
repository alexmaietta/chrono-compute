// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/util/environment.h"

#include <cstdlib>

#include <fmt/format.h>

#include "chrono_compute/util/error.h"

namespace chrono_compute::util {

std::string ReadEnvironmentVariable(const char* name) {
    const char* value = std::getenv(name);
    return value != nullptr ? value : "";
}

void ThrowUnknownChoice(const char* name, std::string_view value,
                        const std::vector<std::string>& names) {
    const bool several = names.size() > 1;
    const std::string alternatives =
        several ? Join({names.begin(), names.end() - 1}) + " or " + names.back() : Join(names);

    throw Error(fmt::format("{} is \"{}\"; it may be {}", name, value, alternatives));
}

}
