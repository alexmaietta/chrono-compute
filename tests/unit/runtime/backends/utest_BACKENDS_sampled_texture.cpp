// SPDX-License-Identifier: BSD-3-Clause

#include <memory>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/backends/IDevice.h"
#include "chrono_compute/runtime/backends/ISampledTexture.h"
#include "chrono_compute/runtime/core/Error.h"
#include "support/DeviceTest.h"

using namespace chrono_compute;

using BACKENDS_sampled_texture = HardwareTextureTest;

namespace {

std::unique_ptr<ITexture> CreateTexture(IDevice& backend, TextureUsage usage)
{
    return backend.CreateTexture(
        {TextureDimension::Texture2D, 2, 2, 1, 1, 1, TextureFormat::R32Float, usage}
    );
}

SamplerDesc DescribeSampler(TextureFilterMode filter_mode)
{
    return {
        filter_mode,
        TextureFilterMode::Closest,
        {TextureAddressMode::Clamp, TextureAddressMode::Wrap, TextureAddressMode::Border},
        BorderTexels::Float,
    };
}

}  // namespace

TEST_F(BACKENDS_sampled_texture, gives_each_sampling_of_a_texture_its_own_handle)
{
    IDevice& backend = GetDevice().GetBackend();
    const std::unique_ptr<ITexture> texture = CreateTexture(backend, TextureUsage::Sampled);
    const std::unique_ptr<ISampledTexture> linear =
        backend.CreateSampledTexture(*texture, DescribeSampler(TextureFilterMode::Linear));
    const std::unique_ptr<ISampledTexture> closest =
        backend.CreateSampledTexture(*texture, DescribeSampler(TextureFilterMode::Closest));

    EXPECT_NE(linear->GetHandle(), closest->GetHandle());
    EXPECT_EQ(linear->GetSamplerDesc().filter_mode, TextureFilterMode::Linear);
    EXPECT_EQ(closest->GetSamplerDesc().address_modes[2], TextureAddressMode::Border);
}

TEST_F(BACKENDS_sampled_texture, shares_samplers_past_the_devices_sampler_limit)
{
    constexpr size_t samplers_nvidia_allows = 4000;
    IDevice& backend = GetDevice().GetBackend();
    const std::unique_ptr<ITexture> texture = CreateTexture(backend, TextureUsage::Sampled);
    const SamplerDesc sampler = DescribeSampler(TextureFilterMode::Linear);

    std::vector<std::unique_ptr<ISampledTexture>> sampled;
    for (size_t index = 0; index <= samplers_nvidia_allows; ++index)
        sampled.push_back(backend.CreateSampledTexture(*texture, sampler));

    EXPECT_EQ(sampled.size(), samplers_nvidia_allows + 1);
}

TEST_F(BACKENDS_sampled_texture, refuses_a_texture_not_made_for_sampling)
{
    IDevice& backend = GetDevice().GetBackend();
    const std::unique_ptr<ITexture> texture = CreateTexture(backend, TextureUsage::CopySource);

    EXPECT_THROW(
        backend.CreateSampledTexture(*texture, DescribeSampler(TextureFilterMode::Closest)),
        ArgumentError
    );
}
