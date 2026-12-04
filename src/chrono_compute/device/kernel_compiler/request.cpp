// SPDX-License-Identifier: BSD-3-Clause
#include "request.h"

#include <algorithm>
#include <optional>
#include <string_view>

#include <fmt/format.h>

#include "chrono_compute/util/error.h"
#include "chrono_compute/util/text.h"
#include "targets.h"

namespace chrono_compute::device::kernel_compiler {
namespace {

constexpr std::string_view kUsage =
    "usage: chrono_compute_kernel_compiler <source.slang> --namespace <name> --header <file> "
    "--output <file> --depfile <file> --targets <spirv;cuda;metal;wgsl;cpu> "
    "[--host-code <file>, required with cpu] "
    "[--determinism <None;RunToRun;CrossBackend>] [--include-directories <directories>] "
    "[--extra-headers <headers>] [--warnings-as-errors]";

template <class Parse> void AppendList(std::string_view list, Parse parse) {
    for (const std::string_view item : util::Split(list, ';')) {
        if (!item.empty()) {
            parse(item);
        }
    }
}

template <class T>
T RequireFound(std::optional<T> found, std::string_view name, std::string_view kind) {
    if (!found) {
        throw util::Error(fmt::format("{} isn't a {}\n{}", name, kind, kUsage));
    }
    return *found;
}

void RequireSet(bool set, std::string_view option) {
    if (!set) {
        throw util::Error(fmt::format("{} is required\n{}", option, kUsage));
    }
}

} // namespace

Request ParseRequest(int count, const char* const* arguments) {
    Request request;
    for (int i = 1; i < count; ++i) {
        const std::string_view argument = arguments[i];
        if (argument == "--warnings-as-errors") {
            request.warningsAsErrors = true;
            continue;
        }
        const bool isOption = argument.substr(0, 2) == "--";
        if (!isOption) {
            request.source = argument;
            continue;
        }
        if (i + 1 == count) {
            throw util::Error(fmt::format("{} needs a value\n{}", argument, kUsage));
        }

        const std::string_view value = arguments[++i];
        if (argument == "--namespace") {
            request.kernelNamespace = value;
        } else if (argument == "--header") {
            request.header = value;
        } else if (argument == "--output") {
            request.output = value;
        } else if (argument == "--host-code") {
            request.hostCode = value;
        } else if (argument == "--depfile") {
            request.depfile = value;
        } else if (argument == "--targets") {
            AppendList(value, [&](std::string_view name) {
                request.targets.push_back(RequireFound(FindTarget(name), name, "kernel target"));
            });
        } else if (argument == "--determinism") {
            AppendList(value, [&](std::string_view name) {
                request.levels.push_back(
                    RequireFound(FindDeterminism(name), name, "determinism level"));
            });
        } else if (argument == "--include-directories") {
            AppendList(value, [&](std::string_view directory) {
                request.includeDirectories.emplace_back(directory);
            });
        } else if (argument == "--extra-headers") {
            AppendList(value,
                       [&](std::string_view header) { request.extraHeaders.emplace_back(header); });
        } else {
            throw util::Error(fmt::format("{} isn't an option\n{}", argument, kUsage));
        }
    }

    RequireSet(!request.source.empty(), "a source");
    RequireSet(!request.kernelNamespace.empty(), "--namespace");
    RequireSet(!request.header.empty(), "--header");
    RequireSet(!request.output.empty(), "--output");
    RequireSet(!request.depfile.empty(), "--depfile");
    RequireSet(!request.targets.empty(), "--targets");
    const bool runsOnHost =
        std::any_of(request.targets.begin(), request.targets.end(),
                    [](KernelTarget target) { return DescribeTarget(target).runsOnHost; });
    RequireSet(!runsOnHost || !request.hostCode.empty(), "--host-code");
    if (request.levels.empty()) {
        request.levels.push_back(Determinism::None);
    }
    return request;
}

} // namespace chrono_compute::device::kernel_compiler
