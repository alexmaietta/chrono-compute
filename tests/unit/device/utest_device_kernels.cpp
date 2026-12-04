// SPDX-License-Identifier: BSD-3-Clause
#include <algorithm>
#include <cstring>
#include <string>
#include <string_view>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>
#include <nlohmann/json.hpp>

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

TEST(Kernels, EveryRequestedLevelIsCompiled) {
    EXPECT_EQ(FindCodes(device::KernelTarget::Spirv, device::Determinism::CrossBackend).size(), 1u);
    EXPECT_TRUE(FindCodes(device::KernelTarget::Spirv, device::Determinism::RunToRun).empty());
}
