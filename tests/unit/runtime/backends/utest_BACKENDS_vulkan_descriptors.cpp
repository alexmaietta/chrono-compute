// SPDX-License-Identifier: BSD-3-Clause

#include <memory>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/backends/IDevice.h"
#include "chrono_compute/runtime/backends/ISampledTexture.h"
#include "chrono_compute/runtime/backends/IStorageTexture.h"
#include "support/DeviceTest.h"

using namespace chrono_compute;

namespace {

class BACKENDS_vulkan_descriptors : public DeviceTest {
  protected:
    void SetUp() override
    {
        if (GetDevice().GetBackendKind() != BackendKind::Vulkan)
            GTEST_SKIP() << "Only Vulkan keeps textures in a descriptor table";
    }
};

std::unique_ptr<ITexture> CreateTexture(IDevice& backend, uint32_t level_count, TextureUsage usage)
{
    constexpr uint32_t side = 8;
    return backend.CreateTexture(
        {TextureDimension::Texture2D, side, side, 1, 1, level_count, TextureFormat::R32Float, usage}
    );
}

}  // namespace

TEST_F(BACKENDS_vulkan_descriptors, reuses_the_handle_of_a_destroyed_sampled_texture)
{
    IDevice& backend = GetDevice().GetBackend();
    const std::unique_ptr<ITexture> texture = CreateTexture(backend, 1, TextureUsage::Sampled);
    const SamplerDesc sampler = {
        TextureFilterMode::Linear,
        TextureFilterMode::Closest,
        {TextureAddressMode::Clamp, TextureAddressMode::Clamp, TextureAddressMode::Clamp},
        BorderTexels::Float,
    };
    std::unique_ptr<ISampledTexture> sampled = backend.CreateSampledTexture(*texture, sampler);
    const uint64_t handle = sampled->GetHandle();

    sampled.reset();
    const std::unique_ptr<ISampledTexture> next = backend.CreateSampledTexture(*texture, sampler);

    EXPECT_EQ(next->GetHandle(), handle);
}

TEST_F(BACKENDS_vulkan_descriptors, gives_each_level_a_handle_and_reuses_merged_runs)
{
    IDevice& backend = GetDevice().GetBackend();
    const TextureUsage usage = TextureUsage::Storage;
    const std::unique_ptr<ITexture> three_levels = CreateTexture(backend, 3, usage);
    const std::unique_ptr<ITexture> two_levels = CreateTexture(backend, 2, usage);
    const std::unique_ptr<ITexture> one_level = CreateTexture(backend, 1, usage);
    const std::unique_ptr<ITexture> four_levels = CreateTexture(backend, 4, usage);

    std::unique_ptr<IStorageTexture> first = backend.CreateStorageTexture(*three_levels);
    std::unique_ptr<IStorageTexture> after = backend.CreateStorageTexture(*one_level);
    const uint64_t start = first->GetFirstLevelHandle();
    EXPECT_EQ(after->GetFirstLevelHandle(), start + 3);

    first.reset();
    std::unique_ptr<IStorageTexture> reused = backend.CreateStorageTexture(*two_levels);
    std::unique_ptr<IStorageTexture> rest = backend.CreateStorageTexture(*one_level);
    EXPECT_EQ(reused->GetFirstLevelHandle(), start);
    EXPECT_EQ(rest->GetFirstLevelHandle(), start + 2);

    reused.reset();
    rest.reset();
    after.reset();
    const std::unique_ptr<IStorageTexture> merged = backend.CreateStorageTexture(*four_levels);
    EXPECT_EQ(merged->GetFirstLevelHandle(), start);
}
