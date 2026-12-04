// SPDX-License-Identifier: BSD-3-Clause
#include "request.h"

#include <algorithm>
#include <optional>
#include <string>
#include <string_view>

#include <fmt/format.h>
#include <fmt/ranges.h>

#include "chrono_compute/util/error.h"
#include "chrono_compute/util/text.h"
#include "targets.h"

namespace chrono_compute::device::kernel_compiler {
namespace {

struct Option {
    std::string_view flag;
    std::string_view value;
    void (*apply)(Request& request, std::string_view value);
};

template <class Parse> void AppendList(std::string_view list, Parse parse) {
    for (const std::string_view item : util::Split(list, ';')) {
        if (!item.empty()) {
            parse(item);
        }
    }
}

std::string DescribeUsage();

template <class T>
T RequireFound(std::optional<T> found, std::string_view name, std::string_view kind) {
    if (!found) {
        throw util::Error(fmt::format("{} isn't a {}\n{}", name, kind, DescribeUsage()));
    }
    return *found;
}

constexpr Option kOptions[] = {
    {"--namespace", "name",
     [](Request& request, std::string_view value) { request.kernelNamespace = value; }},
    {"--header", "file", [](Request& request, std::string_view value) { request.header = value; }},
    {"--output", "file", [](Request& request, std::string_view value) { request.output = value; }},
    {"--host-code", "file",
     [](Request& request, std::string_view value) { request.hostCode = value; }},
    {"--depfile", "file",
     [](Request& request, std::string_view value) { request.depfile = value; }},
    {"--targets", "targets",
     [](Request& request, std::string_view value) {
         AppendList(value, [&](std::string_view name) {
             request.targets.push_back(RequireFound(FindTarget(name), name, "kernel target"));
         });
     }},
    {"--determinism", "levels",
     [](Request& request, std::string_view value) {
         AppendList(value, [&](std::string_view name) {
             request.levels.push_back(
                 RequireFound(FindDeterminism(name), name, "determinism level"));
         });
     }},
    {"--include-directories", "directories",
     [](Request& request, std::string_view value) {
         AppendList(value, [&](std::string_view directory) {
             request.includeDirectories.emplace_back(directory);
         });
     }},
    {"--extra-headers", "headers",
     [](Request& request, std::string_view value) {
         AppendList(value,
                    [&](std::string_view header) { request.extraHeaders.emplace_back(header); });
     }},
    {"--warnings-as-errors", "",
     [](Request& request, std::string_view) { request.warningsAsErrors = true; }},
};

std::string DescribeUsage() {
    std::string usage = "usage: chrono_compute_kernel_compiler <source.slang>";
    for (const Option& option : kOptions) {
        usage += option.value.empty() ? fmt::format(" [{}]", option.flag)
                                      : fmt::format(" {} <{}>", option.flag, option.value);
    }

    std::vector<std::string_view> targets;
    for (const TargetProfile& profile : ListTargets()) {
        targets.push_back(profile.name);
    }
    usage += fmt::format("\ntargets are {}, and cpu needs --host-code", fmt::join(targets, ";"));
    usage += fmt::format("\nlevels are {}, None by default",
                         fmt::join(ListDeterminismEnumerators(), ";"));
    return usage;
}

const Option& FindOption(std::string_view flag) {
    const auto found = std::find_if(std::begin(kOptions), std::end(kOptions),
                                    [&](const Option& option) { return option.flag == flag; });
    if (found == std::end(kOptions)) {
        throw util::Error(fmt::format("{} isn't an option\n{}", flag, DescribeUsage()));
    }
    return *found;
}

void RequireSet(bool set, std::string_view option) {
    if (!set) {
        throw util::Error(fmt::format("{} is required\n{}", option, DescribeUsage()));
    }
}

void RequireComplete(const Request& request) {
    RequireSet(!request.source.empty(), "a source");
    RequireSet(!request.kernelNamespace.empty(), "--namespace");
    RequireSet(!request.header.empty(), "--header");
    RequireSet(!request.output.empty(), "--output");
    RequireSet(!request.depfile.empty(), "--depfile");
    RequireSet(!request.targets.empty(), "--targets");

    const bool emitsHostCode =
        std::any_of(request.targets.begin(), request.targets.end(), [](KernelTarget target) {
            return DescribeTarget(target).payload == Payload::HostCode;
        });
    RequireSet(!emitsHostCode || !request.hostCode.empty(), "--host-code");
}

} // namespace

Request ParseRequest(util::Span<const std::string_view> arguments) {
    Request request;
    for (size_t i = 0; i < arguments.size(); ++i) {
        const std::string_view argument = arguments[i];
        const bool isOption = argument.substr(0, 2) == "--";
        if (!isOption) {
            request.source = argument;
            continue;
        }

        const Option& option = FindOption(argument);
        const bool needsValue = !option.value.empty();
        if (needsValue && i + 1 == arguments.size()) {
            throw util::Error(fmt::format("{} needs a value\n{}", argument, DescribeUsage()));
        }
        option.apply(request, needsValue ? arguments[++i] : std::string_view());
    }

    RequireComplete(request);
    if (request.levels.empty()) {
        request.levels.push_back(Determinism::None);
    }
    return request;
}

} // namespace chrono_compute::device::kernel_compiler
