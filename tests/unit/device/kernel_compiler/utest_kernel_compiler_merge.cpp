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
constexpr size_t kParamsBytesPastMinimum = 132;

ReflectedParams DescribeParams(ParamsPassing passing, size_t bytes = kParamsBytes) {
    return {"::Params", {bytes, {{"data", 0}, {"count", 8}}, {0}}, passing};
}

ReflectedEntry DescribeEntry(std::string name, std::vector<uint32_t> pointerOffsets = {0}) {
    ReflectedParams params = DescribeParams(ParamsPassing::ByValue);
    params.layout.pointerOffsets = std::move(pointerOffsets);
    return {std::move(name), {kGroupThreads, 1, 1}, params};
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
    EXPECT_EQ(entries[0].layout.value_or(ParamsLayout{}).pointerOffsets,
              (std::vector<uint32_t>{0}));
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
                      DescribeCode(KernelTarget::Metal, {{"Fill", {kGroupThreads, 1, 1}, {}}})});
    });

    EXPECT_EQ(message, "Fill takes ::Params for cuda but no params for metal");
}

TEST(KernelCompilerMerge, LayoutsMustAgreeAcrossTargets) {
    const std::string message = test::CatchError([] {
        MergeEntries({DescribeCode(KernelTarget::Spirv, {DescribeEntry("Fill")}),
                      DescribeCode(KernelTarget::Metal, {DescribeEntry("Fill", {8})})});
    });

    EXPECT_EQ(message, "Fill lays out ::Params differently for spirv and metal");
}

TEST(KernelCompilerMerge, PassingMustAgreeAcrossTargets) {
    const ReflectedEntry byAddress{
        "Fill", {kGroupThreads, 1, 1}, DescribeParams(ParamsPassing::ByAddress)};

    const std::string message = test::CatchError([&] {
        MergeEntries({DescribeCode(KernelTarget::Spirv, {DescribeEntry("Fill")}),
                      DescribeCode(KernelTarget::Cpu, {byAddress})});
    });

    EXPECT_EQ(message, "Fill takes its params by value for spirv but by address for cpu");
}

TEST(KernelCompilerMerge, OnlyParamsByAddressMayPassTheVulkanMinimum) {
    const ReflectedEntry large{"Fill",
                               {kGroupThreads, 1, 1},
                               DescribeParams(ParamsPassing::ByValue, kParamsBytesPastMinimum)};
    const ReflectedEntry largeByAddress{
        "Fill",
        {kGroupThreads, 1, 1},
        DescribeParams(ParamsPassing::ByAddress, kParamsBytesPastMinimum)};

    const std::string message =
        test::CatchError([&] { MergeEntries({DescribeCode(KernelTarget::Cpu, {large})}); });
    const std::vector<KernelEntry> merged =
        MergeEntries({DescribeCode(KernelTarget::Cpu, {largeByAddress})});

    EXPECT_EQ(message, "Fill takes 132 bytes of params by value, more than the 128 every Vulkan "
                       "device accepts, so declare them as uniform Ptr<::Params> to pass them by "
                       "address");
    ASSERT_EQ(merged.size(), 1u);
    EXPECT_EQ(merged[0].passing, ParamsPassing::ByAddress);
}

} // namespace
} // namespace chrono_compute::device::kernel_compiler
