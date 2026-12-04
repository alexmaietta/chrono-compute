// SPDX-License-Identifier: BSD-3-Clause
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "merge.h"
#include "unit/device/kernel_compiler/catch_error.h"

namespace chrono_compute::device::kernel_compiler {
namespace {

constexpr uint32_t kGroupThreads = 64;
constexpr size_t kParamsBytes = 16;

ReflectedEntry DescribeEntry(std::string name, std::vector<uint32_t> pointerOffsets = {0}) {
    const ParamsLayout layout{kParamsBytes, {{"data", 0}, {"count", 8}}, std::move(pointerOffsets)};
    return {std::move(name), {kGroupThreads, 1, 1}, ReflectedParams{"::Params", layout}};
}

CompiledCode DescribeCode(KernelTarget target, std::vector<ReflectedEntry> entries) {
    return {target, Determinism::None, "code", std::move(entries)};
}

TEST(KernelCompilerMerge, EntriesMergeAcrossTargets) {
    const std::vector<KernelEntry> entries =
        MergeEntries({DescribeCode(KernelTarget::Spirv, {DescribeEntry("Fill"), {"Clear", {}, {}}}),
                      DescribeCode(KernelTarget::Cpu, {DescribeEntry("Fill")})});

    ASSERT_EQ(entries.size(), 2u);
    EXPECT_EQ(entries[0].name, "Fill");
    EXPECT_EQ(entries[0].paramsType, "::Params");
    ASSERT_TRUE(entries[0].layout);
    EXPECT_EQ(entries[0].layout->pointerOffsets, (std::vector<uint32_t>{0}));
    EXPECT_EQ(entries[1].name, "Clear");
    EXPECT_FALSE(entries[1].paramsType);
}

TEST(KernelCompilerMerge, GroupSizesMustAgree) {
    ReflectedEntry smaller = DescribeEntry("Fill");
    smaller.groupSize.x = kGroupThreads / 2;

    const std::string message = test::CatchError([&] {
        MergeEntries({DescribeCode(KernelTarget::Spirv, {DescribeEntry("Fill")}),
                      DescribeCode(KernelTarget::Cpu, {smaller})});
    });

    EXPECT_EQ(message, "Fill runs groups of 64x1x1 for spirv but 32x1x1 for cpu");
}

TEST(KernelCompilerMerge, ParamsTypesMustAgree) {
    const std::string message = test::CatchError([] {
        MergeEntries({DescribeCode(KernelTarget::Cuda, {DescribeEntry("Fill")}),
                      DescribeCode(KernelTarget::Wgsl, {{"Fill", {kGroupThreads, 1, 1}, {}}})});
    });

    EXPECT_EQ(message, "Fill takes ::Params for cuda but no params for wgsl");
}

TEST(KernelCompilerMerge, LayoutsMustAgreeWhereCppSharesThem) {
    const std::string message = test::CatchError([] {
        MergeEntries({DescribeCode(KernelTarget::Spirv, {DescribeEntry("Fill")}),
                      DescribeCode(KernelTarget::Metal, {DescribeEntry("Fill", {8})})});
    });

    EXPECT_EQ(message, "Fill lays out ::Params differently for spirv and metal");
}

TEST(KernelCompilerMerge, WgslKeepsItsOwnLayout) {
    const std::vector<KernelEntry> entries =
        MergeEntries({DescribeCode(KernelTarget::Wgsl, {DescribeEntry("Fill", {8})}),
                      DescribeCode(KernelTarget::Spirv, {DescribeEntry("Fill")})});

    ASSERT_TRUE(entries[0].layout);
    EXPECT_EQ(entries[0].layout->pointerOffsets, (std::vector<uint32_t>{0}));
}

} // namespace
} // namespace chrono_compute::device::kernel_compiler
