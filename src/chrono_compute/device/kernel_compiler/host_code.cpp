// SPDX-License-Identifier: BSD-3-Clause
#include "host_code.h"

#include <algorithm>

#include <fmt/format.h>

#include "targets.h"

namespace chrono_compute::device::kernel_compiler {
namespace {

constexpr std::string_view kHostCodeBegin =
    "#pragma once\n\n"
    "#if defined(_MSC_VER) && !defined(__clang__)\n"
    "#pragma warning(push, 0)\n"
    "#else\n"
    "#pragma GCC system_header\n"
    "#endif\n\n"
    "#include \"chrono_compute/device/kernels/host_prelude.h\"\n\n"
    "namespace {\n\n";

constexpr std::string_view kHostCodeEnd = "} // namespace\n\n"
                                          "#if defined(_MSC_VER) && !defined(__clang__)\n"
                                          "#pragma warning(pop)\n"
                                          "#endif\n";

constexpr std::string_view kCooperativeCalls[] = {"HostGroupBarrier(", "HostGroupArray<"};

std::string_view ScheduleLanes(const CompiledCode& code) {
    const bool cooperative = std::any_of(
        std::begin(kCooperativeCalls), std::end(kCooperativeCalls),
        [&](std::string_view call) { return code.bytes.find(call) != std::string::npos; });
    return cooperative ? "Cooperative" : "Sequential";
}

} // namespace

std::string FormatHostCode(const CompiledModule& compiled) {
    std::string out(kHostCodeBegin);
    for (size_t i = 0; i < compiled.codes.size(); ++i) {
        const CompiledCode& code = compiled.codes[i];
        if (DescribeTarget(code.target).payload == Payload::HostCode) {
            out += fmt::format("namespace cpu{0} {{\n\n{1}\n}} // namespace cpu{0}\n\n", i,
                               code.bytes);
        }
    }
    return out + std::string(kHostCodeEnd);
}

std::string FormatHostKernel(size_t index, const CompiledCode& code, std::string_view entry) {
    return fmt::format("{{&::chrono_compute::device::RunHostGroups<&cpu{0}::{1}>, "
                       "&::chrono_compute::device::RunHostThread<&cpu{0}::{1}_Thread>, "
                       "::chrono_compute::device::LaneSchedule::{2}}}",
                       index, entry, ScheduleLanes(code));
}

} // namespace chrono_compute::device::kernel_compiler
