// SPDX-License-Identifier: BSD-3-Clause
#include <string>
#include <string_view>
#include <vector>

#include <gtest/gtest.h>

#include "compile.h"
#include "unit/device/kernel_compiler/catch_error.h"

namespace chrono_compute::device::kernel_compiler {
namespace {

Request DescribeRequest(std::string_view fixture, std::vector<KernelTarget> targets) {
    Request request;
    request.source = std::string(CHRONO_COMPUTE_TEST_FIXTURES "/") + std::string(fixture);
    request.targets = std::move(targets);
    request.levels = {Determinism::None};
    request.includeDirectories = {CHRONO_COMPUTE_TEST_INCLUDE};
    return request;
}

CompiledModule CompileFixture(std::vector<KernelTarget> targets) {
    return CompileModule(DescribeRequest("reflected.slang", std::move(targets)));
}

std::vector<std::string> ListNames(const CompiledCode& code) {
    std::vector<std::string> names;
    names.reserve(code.entries.size());
    for (const ReflectedEntry& entry : code.entries) {
        names.push_back(entry.name);
    }
    return names;
}

TEST(KernelCompilerCompile, ReflectsGroupSizeFieldsAndNestedPointers) {
    const CompiledModule compiled = CompileFixture({KernelTarget::Cpu});

    ASSERT_EQ(compiled.codes.size(), 1u);
    ASSERT_EQ(compiled.codes[0].entries.size(), 1u);
    const ReflectedEntry& entry = compiled.codes[0].entries[0];
    EXPECT_EQ(entry.groupSize.x, 8u);
    EXPECT_EQ(entry.groupSize.y, 4u);
    const ReflectedParams params = entry.params.value_or(ReflectedParams{});
    EXPECT_EQ(params.type, "::fixture::ReflectedParams");

    const ParamsLayout& layout = params.layout;
    EXPECT_EQ(layout.bytes, 40u);
    EXPECT_EQ(layout.pointerOffsets, (std::vector<uint32_t>{0, 16}));
    ASSERT_EQ(layout.fields.size(), 3u);
    EXPECT_EQ(layout.fields[2].name, "scale");
    EXPECT_EQ(layout.fields[2].offset, 36u);
}

TEST(KernelCompilerCompile, HipCompilesCudaSourceWithItsOwnPreludeAndDefine) {
    const CompiledModule compiled = CompileFixture({KernelTarget::Cuda, KernelTarget::Hip});

    ASSERT_EQ(compiled.codes.size(), 2u);
    const CompiledCode& cuda = compiled.codes[0];
    const CompiledCode& hip = compiled.codes[1];
    EXPECT_EQ(cuda.bytes.rfind("#include \"slang-cuda-prelude.h\"\n", 0), 0u);
    EXPECT_EQ(hip.bytes.rfind("#include \"chrono-compute-hip-prelude.h\"\n", 0), 0u);
    EXPECT_EQ(hip.bytes.find("slang-cuda-prelude"), std::string::npos);
    EXPECT_EQ(ListNames(cuda), (std::vector<std::string>{"Reflected"}));
    EXPECT_EQ(ListNames(hip), (std::vector<std::string>{"Reflected", "OnlyOnHip"}));
}

TEST(KernelCompilerCompile, DeterministicLevelsRejectFloatAtomicSums) {
    Request request = DescribeRequest("float_sum.slang", {KernelTarget::Cpu});
    CompileModule(request);
    request.levels = {Determinism::CrossBackend};

    const std::string message = test::CatchError([&] { CompileModule(request); });

    EXPECT_NE(message.find("float AtomicAdd sums in arrival order"), std::string::npos) << message;
}

TEST(KernelCompilerCompile, WarningsFailOnlyWhenTheyAreErrors) {
    Request request = DescribeRequest("narrowing.slang", {KernelTarget::Spirv});
    CompileModule(request);
    request.warningsAsErrors = true;

    const std::string message = test::CatchError([&] { CompileModule(request); });

    EXPECT_NE(message.find("error[E30081]"), std::string::npos) << message;
}

TEST(KernelCompilerCompile, PointerParamsPassByAddressWithTheirPointeeLayout) {
    const CompiledModule compiled = CompileModule(
        DescribeRequest("by_address.slang", {KernelTarget::Spirv, KernelTarget::Cpu}));

    ASSERT_EQ(compiled.codes.size(), 2u);
    for (const CompiledCode& code : compiled.codes) {
        ASSERT_EQ(code.entries.size(), 1u);
        const ReflectedParams params = code.entries[0].params.value_or(ReflectedParams{});
        EXPECT_EQ(params.type, "::fixture::ReflectedParams");
        EXPECT_EQ(params.passing, ParamsPassing::ByAddress);
        EXPECT_EQ(params.layout.bytes, 40u);
        EXPECT_EQ(params.layout.pointerOffsets, (std::vector<uint32_t>{0, 16}));
    }
}

} // namespace
} // namespace chrono_compute::device::kernel_compiler
