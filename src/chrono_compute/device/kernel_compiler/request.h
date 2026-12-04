// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <filesystem>
#include <string>
#include <string_view>
#include <vector>

#include "chrono_compute/device/programs/entry_point.h"
#include "chrono_compute/util/span.h"

namespace chrono_compute::device::kernel_compiler {

struct Request {
    std::filesystem::path source;
    std::string kernelNamespace;
    std::filesystem::path header;
    std::filesystem::path output;
    std::filesystem::path hostCode;
    std::filesystem::path depfile;
    std::vector<KernelTarget> targets;
    std::vector<Determinism> levels;
    std::vector<std::filesystem::path> includeDirectories;
    std::vector<std::string> extraHeaders;
    bool warningsAsErrors = false;
};

Request ParseRequest(util::Span<const std::string_view> arguments);

} // namespace chrono_compute::device::kernel_compiler
