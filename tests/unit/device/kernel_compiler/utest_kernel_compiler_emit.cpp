// SPDX-License-Identifier: BSD-3-Clause
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "emit.h"
#include "host_code.h"
#include "unit/device/kernel_compiler/catch_error.h"

namespace chrono_compute::device::kernel_compiler {
namespace {

constexpr uint32_t kGroupThreads = 64;
constexpr size_t kParamsBytes = 40;

Request DescribeRequest(std::filesystem::path source) {
    Request request;
    request.source = std::move(source);
    request.kernelNamespace = "fixture";
    request.header = "reflected.h";
    request.output = "reflected.cpp";
    request.hostCode = "reflected.host.h";
    request.includeDirectories = {CHRONO_COMPUTE_TEST_FIXTURES};
    return request;
}

KernelEntry DescribeEntry() {
    const ParamsLayout layout{kParamsBytes, {{"spans", 0}, {"total", 32}}, {0, 16}};
    return {"Reflected", {kGroupThreads, 1, 1}, "::fixture::ReflectedParams", layout};
}

bool Contains(const std::string& text, std::string_view part) {
    return text.find(part) != std::string::npos;
}

TEST(KernelCompilerEmit, HeaderChecksTheParamsLayoutAgainstCpp) {
    const std::string header = FormatHeader(
        DescribeRequest(CHRONO_COMPUTE_TEST_FIXTURES "/reflected.slang"), {DescribeEntry()});

    EXPECT_TRUE(Contains(header, "#include \"reflected.h\"")) << header;
    EXPECT_TRUE(Contains(header, "kReflectedPointerOffsets[] = {0, 16};")) << header;
    EXPECT_TRUE(Contains(header, "static_assert(sizeof(::fixture::ReflectedParams) == 40,"))
        << header;
    EXPECT_TRUE(
        Contains(header, "static_assert(offsetof(::fixture::ReflectedParams, total) == 32,"))
        << header;
}

TEST(KernelCompilerEmit, EntryPointsSayHowTheirParamsPass) {
    KernelEntry byAddress = DescribeEntry();
    byAddress.passing = ParamsPassing::ByAddress;

    const std::string header =
        FormatHeader(DescribeRequest(CHRONO_COMPUTE_TEST_FIXTURES "/reflected.slang"), {byAddress});

    EXPECT_TRUE(Contains(header, "kReflectedPointerOffsets, "
                                 "::chrono_compute::device::ParamsPassing::ByAddress};"))
        << header;
}

TEST(KernelCompilerEmit, ParamsNeedAHeaderDeclaringThemForCpp) {
    const std::string message = test::CatchError(
        [] { FormatHeader(DescribeRequest("undeclared/undeclared.slang"), {DescribeEntry()}); });

    EXPECT_TRUE(
        Contains(message, "Reflected takes ::fixture::ReflectedParams, so the kernel needs "))
        << message;
}

TEST(KernelCompilerEmit, ModuleCodeGetsARowPerEntry) {
    const CompiledModule compiled{{{KernelTarget::Spirv,
                                    Determinism::None,
                                    "spirv",
                                    {{"First", {}, {}}, {"Second", {}, {}}}}},
                                  {}};

    const std::string source = FormatSource(DescribeRequest("reflected.slang"), compiled);

    EXPECT_TRUE(Contains(source, "\"First\", {kCode0, sizeof(kCode0)}")) << source;
    EXPECT_TRUE(Contains(source, "\"Second\", {kCode0, sizeof(kCode0)}")) << source;
}

TEST(KernelCompilerEmit, HostRowsAdaptEachEntryAndScheduleBarriersCooperatively) {
    const CompiledModule compiled{{{KernelTarget::Cpu,
                                    Determinism::None,
                                    "void Sync() { HostGroupBarrier(); }",
                                    {{"Sync", {}, {}}}}},
                                  {}};

    const std::string source = FormatSource(DescribeRequest("reflected.slang"), compiled);
    const std::string host = FormatHostCode(compiled);

    EXPECT_TRUE(Contains(source,
                         "\"Sync\", {}, {&::chrono_compute::device::RunHostGroups<&cpu0::Sync>, "
                         "&::chrono_compute::device::RunHostThread<&cpu0::Sync_Thread>, "
                         "::chrono_compute::device::LaneSchedule::Cooperative}"))
        << source;
    EXPECT_TRUE(Contains(host, "#include \"chrono_compute/device/kernels/host_prelude.h\""))
        << host;
    EXPECT_TRUE(Contains(host, "namespace cpu0 {\n\nvoid Sync() { HostGroupBarrier(); }")) << host;
}

} // namespace
} // namespace chrono_compute::device::kernel_compiler
