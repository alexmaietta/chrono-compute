// SPDX-License-Identifier: BSD-3-Clause
#include "host_code.h"

#include <algorithm>

#include <fmt/format.h>

#include "targets.h"

namespace chrono_compute::device::kernel_compiler {
namespace {

constexpr std::string_view kHostCodeBegin = "#pragma once\n\n"
                                            "#if defined(_MSC_VER) && !defined(__clang__)\n"
                                            "#pragma warning(push, 0)\n"
                                            "#else\n"
                                            "#pragma GCC system_header\n"
                                            "#endif\n\n"
                                            "#include \"slang-cpp-prelude.h\"\n\n"
                                            "#include \"chrono_compute/device/kernels/"
                                            "host_runtime.h\"\n\n"
                                            "#undef SLANG_PRELUDE_EXPORT\n"
                                            "#define SLANG_PRELUDE_EXPORT\n\n"
                                            "namespace {\n\n";

constexpr std::string_view kHostCodeEnd = "} // namespace\n\n"
                                          "#if defined(_MSC_VER) && !defined(__clang__)\n"
                                          "#pragma warning(pop)\n"
                                          "#endif\n";

constexpr std::string_view kCooperativeCalls[] = {"HostGroupBarrier(", "HostGroupArray<"};

void AppendEntryWrappers(std::string& out, std::string_view entry) {
    out += fmt::format(
        "void RunGroups_{0}(const ::chrono_compute::device::GroupRange& groups, void* params) {{\n"
        "    ComputeVaryingInput input = {{{{groups.begin.x, groups.begin.y, groups.begin.z}},\n"
        "                                  {{groups.end.x, groups.end.y, groups.end.z}}}};\n"
        "    {0}(&input, params, nullptr);\n"
        "}}\n\n"
        "void RunThread_{0}(const ::chrono_compute::device::ThreadIndex& thread, void* params) {{\n"
        "    ComputeThreadVaryingInput input = {{{{thread.group.x, thread.group.y, "
        "thread.group.z}},\n"
        "                                        {{thread.thread.x, thread.thread.y, "
        "thread.thread.z}}}};\n"
        "    {0}_Thread(&input, params, nullptr);\n"
        "}}\n\n",
        entry);
}

void AppendHostKernels(std::string& out, size_t index, const CompiledCode& code) {
    out += fmt::format("namespace cpu{} {{\n\n{}\n", index, code.bytes);
    for (const ReflectedEntry& entry : code.entries) {
        AppendEntryWrappers(out, entry.name);
    }
    out += fmt::format("}} // namespace cpu{}\n\n", index);
}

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
            AppendHostKernels(out, i, code);
        }
    }
    return out + std::string(kHostCodeEnd);
}

std::string FormatHostKernel(size_t index, const CompiledCode& code, std::string_view entry) {
    return fmt::format("{{&cpu{0}::RunGroups_{1}, &cpu{0}::RunThread_{1}, "
                       "::chrono_compute::device::LaneSchedule::{2}}}",
                       index, entry, ScheduleLanes(code));
}

} // namespace chrono_compute::device::kernel_compiler
