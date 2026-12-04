// SPDX-License-Identifier: BSD-3-Clause
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "compile.h"

namespace chrono_compute::device::kernel_compiler {
namespace {

CompiledModule CompileFixture(std::vector<KernelTarget> targets) {
    Request request;
    request.source = CHRONO_COMPUTE_TEST_FIXTURES "/reflected.slang";
    request.targets = std::move(targets);
    request.levels = {Determinism::None};
    request.includeDirectories = {CHRONO_COMPUTE_TEST_INCLUDE};
    return CompileModule(request);
}

std::vector<std::string> ListNames(const CompiledCode& code) {
    std::vector<std::string> names;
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
    ASSERT_TRUE(entry.params);
    EXPECT_EQ(entry.params->type, "::fixture::ReflectedParams");

    const ParamsLayout& layout = entry.params->layout;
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

} // namespace
} // namespace chrono_compute::device::kernel_compiler
