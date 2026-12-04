// SPDX-License-Identifier: BSD-3-Clause
#include <algorithm>
#include <cstring>
#include <stdexcept>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

#include "chrono_compute_device_tests/arithmetic.h"
#include "chrono_compute_device_tests/group.h"
#include "chrono_compute_device_tests/scale.h"

using namespace chrono_compute;

namespace {

constexpr size_t kHashDigits = 16;
constexpr uint32_t kSpirvMagic = 0x07230203;

std::vector<const device::EmbeddedCode*> FindCodes(device::KernelTarget target,
                                                   device::Determinism level) {
    std::vector<const device::EmbeddedCode*> found;
    for (const device::EmbeddedCode& code : test::kernels::scale.code) {
        if (code.target == target && code.determinism == level) {
            found.push_back(&code);
        }
    }
    return found;
}

std::vector<std::string> ListEntries(device::KernelTarget target) {
    std::vector<std::string> entries;
    for (const device::EmbeddedCode* code : FindCodes(target, device::Determinism::None)) {
        entries.emplace_back(code->entry);
    }
    std::sort(entries.begin(), entries.end());
    return entries;
}

std::string_view ReadText(const device::EmbeddedCode& code) {
    return {reinterpret_cast<const char*>(code.bytes.data()), code.bytes.size()};
}

std::vector<std::string> ListReflectedEntries(const device::EmbeddedCode& code) {
    const nlohmann::json reflection = nlohmann::json::parse(code.reflection);
    std::vector<std::string> entries;
    for (const nlohmann::json& entry : reflection["entryPoints"]) {
        entries.push_back(entry["name"]);
    }
    std::sort(entries.begin(), entries.end());
    return entries;
}

} // namespace

TEST(Kernels, ModuleIsNamedForItsSource) {
    EXPECT_EQ(test::kernels::scale.name, "scale");
    EXPECT_EQ(test::kernels::scale.hash.size(), kHashDigits);
}

TEST(Kernels, EntryPointsCarryTheirParams) {
    static_assert(
        std::is_same_v<decltype(test::kernels::Scale)::Params, test::kernels::ScaleParams>);
    static_assert(std::is_same_v<decltype(test::kernels::Clear)::Params, device::NoParams>);

    EXPECT_EQ(test::kernels::Scale.Name(), "Scale");
    EXPECT_EQ(test::kernels::Scale.ParamBytes(), sizeof(test::kernels::ScaleParams));
    EXPECT_EQ(&test::kernels::Scale.Module(), &test::kernels::scale);
    EXPECT_EQ(test::kernels::Clear.ParamBytes(), 0u);
    EXPECT_EQ(test::kernels::Scale.GroupSize().x, 64u);
    EXPECT_EQ(test::kernels::Scale.GroupSize().y, 1u);
}

TEST(Kernels, SpirvHoldsTheWholeModule) {
    const std::vector<const device::EmbeddedCode*> codes =
        FindCodes(device::KernelTarget::Spirv, device::Determinism::None);
    ASSERT_EQ(codes.size(), 1u);
    ASSERT_GE(codes[0]->bytes.size(), sizeof(kSpirvMagic));

    uint32_t magic = 0;
    std::memcpy(&magic, codes[0]->bytes.data(), sizeof(magic));
    EXPECT_EQ(magic, kSpirvMagic);
    EXPECT_TRUE(codes[0]->entry.empty());
    EXPECT_EQ(ListReflectedEntries(*codes[0]), (std::vector<std::string>{"Clear", "Scale"}));
}

TEST(Kernels, CudaIncludesItsPreludeRatherThanEmbeddingIt) {
    const std::vector<const device::EmbeddedCode*> codes =
        FindCodes(device::KernelTarget::Cuda, device::Determinism::None);
    ASSERT_EQ(codes.size(), 1u);

    const std::string_view source = ReadText(*codes[0]);
    EXPECT_NE(source.find("#include \"slang-cuda-prelude.h\""), std::string_view::npos);
    EXPECT_NE(source.find("Scale"), std::string_view::npos);
    EXPECT_NE(source.find("Clear"), std::string_view::npos);
}

TEST(Kernels, MetalAndWgslHoldOneCodePerEntry) {
    EXPECT_EQ(ListEntries(device::KernelTarget::Metal),
              (std::vector<std::string>{"Clear", "Scale"}));
    EXPECT_EQ(ListEntries(device::KernelTarget::Wgsl), (std::vector<std::string>{"Scale"}));
}

TEST(Kernels, CpuRunsEachEntryOnTheHost) {
    EXPECT_EQ(ListEntries(device::KernelTarget::Cpu), (std::vector<std::string>{"Clear", "Scale"}));

    const std::vector<const device::EmbeddedCode*> codes =
        FindCodes(device::KernelTarget::Cpu, device::Determinism::CrossBackend);
    const auto scale = std::find_if(codes.begin(), codes.end(),
                                    [](const auto* code) { return code->entry == "Scale"; });
    ASSERT_NE(scale, codes.end());
    EXPECT_TRUE((*scale)->bytes.empty());

    std::vector<float> values = {1.0f, 2.0f, 3.0f};
    test::kernels::ScaleParams params{device::Ptr<float>(reinterpret_cast<uint64_t>(values.data())),
                                      uint32_t(values.size()), 2.0f};
    (*scale)->host.runGroups({{0, 0, 0}, {1, 1, 1}}, &params);
    EXPECT_EQ(values, (std::vector<float>{2.0f, 4.0f, 6.0f}));

    (*scale)->host.runThread({{0, 0, 0}, {1, 0, 0}}, &params);
    EXPECT_EQ(values, (std::vector<float>{2.0f, 8.0f, 6.0f}));
}

TEST(Kernels, OnlyGroupSynchronizedKernelsRunCooperatively) {
    const auto findSchedule = [](const device::KernelModule& module, std::string_view entry) {
        for (const device::EmbeddedCode& code : module.code) {
            if (code.target == device::KernelTarget::Cpu && code.entry == entry) {
                return code.host.schedule;
            }
        }
        throw std::logic_error("no CPU code for the entry");
    };

    EXPECT_EQ(findSchedule(test::kernels::arithmetic, "AddScalar"),
              device::LaneSchedule::Sequential);
    EXPECT_EQ(findSchedule(test::kernels::group, "SumGroups"), device::LaneSchedule::Cooperative);
}

TEST(Kernels, EveryRequestedLevelIsCompiled) {
    EXPECT_EQ(FindCodes(device::KernelTarget::Spirv, device::Determinism::CrossBackend).size(), 1u);
    EXPECT_TRUE(FindCodes(device::KernelTarget::Spirv, device::Determinism::RunToRun).empty());
}
