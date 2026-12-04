// SPDX-License-Identifier: BSD-3-Clause
#include <string_view>
#include <vector>

#include <gtest/gtest.h>

#include "request.h"
#include "unit/device/kernel_compiler/catch_error.h"

namespace chrono_compute::device::kernel_compiler {
namespace {

std::vector<std::string_view> ListArguments(std::string_view targets) {
    return {"kernels.slang", "--namespace", "kernels",   "--header",  "kernels.h", "--output",
            "kernels.cpp",   "--depfile",   "kernels.d", "--targets", targets};
}

TEST(KernelCompilerRequest, ListsSkipEmptyItemsAndTheLevelDefaultsToNone) {
    std::vector<std::string_view> arguments = ListArguments("spirv;;hip");
    arguments.insert(arguments.end(), {"--include-directories", "first;second"});

    const Request request = ParseRequest(arguments);

    EXPECT_EQ(request.targets, (std::vector<KernelTarget>{KernelTarget::Spirv, KernelTarget::Hip}));
    EXPECT_EQ(request.levels, (std::vector<Determinism>{Determinism::None}));
    EXPECT_EQ(request.includeDirectories.size(), 2u);
    EXPECT_EQ(request.kernelNamespace, "kernels");
    EXPECT_FALSE(request.warningsAsErrors);
}

TEST(KernelCompilerRequest, SwitchesTakeNoValue) {
    std::vector<std::string_view> arguments = ListArguments("spirv");
    arguments.insert(arguments.begin() + 1, "--warnings-as-errors");

    const Request request = ParseRequest(arguments);

    EXPECT_TRUE(request.warningsAsErrors);
    EXPECT_EQ(request.kernelNamespace, "kernels");
}

TEST(KernelCompilerRequest, HostCodeTargetsNeedAHostCodeFile) {
    const std::string message = test::CatchError([] { ParseRequest(ListArguments("cpu")); });

    EXPECT_EQ(message.rfind("--host-code is required\n", 0), 0u) << message;
}

TEST(KernelCompilerRequest, UnknownTargetsListTheKnownOnes) {
    const std::string message = test::CatchError([] { ParseRequest(ListArguments("vulkan")); });

    EXPECT_EQ(message.rfind("vulkan isn't a kernel target\n", 0), 0u) << message;
    EXPECT_NE(message.find("targets are spirv;cuda;hip;metal;wgsl;cpu"), std::string::npos)
        << message;
}

} // namespace
} // namespace chrono_compute::device::kernel_compiler
