// SPDX-License-Identifier: BSD-3-Clause
#include <cstddef>
#include <string_view>

#include <gtest/gtest.h>

#include "chrono_compute/device/device.h"
#include "chrono_compute/device/memory/texture.h"

namespace chrono_compute::device {
namespace {

TEST(Formats, DescribeTheirBlocks) {
    const FormatInfo bc7 = DescribeFormat(Format::Bc7Srgb);
    const FormatInfo halfs = DescribeFormat(Format::Rgba16Float);
    const FormatInfo astc = DescribeFormat(Format::Astc10x6Unorm);

    EXPECT_EQ(bc7.blockWidth, 4u);
    EXPECT_EQ(bc7.blockHeight, 4u);
    EXPECT_EQ(bc7.bytesPerBlock, 16u);
    EXPECT_TRUE(bc7.srgb);
    EXPECT_TRUE(bc7.compressed);
    EXPECT_EQ(halfs.bytesPerBlock, 8u);
    EXPECT_EQ(halfs.encoding, FormatEncoding::Float);
    EXPECT_FALSE(halfs.compressed);
    EXPECT_EQ(astc.blockWidth, 10u);
    EXPECT_EQ(astc.blockHeight, 6u);
    EXPECT_EQ(DescribeFormat(Format::D24UnormS8Uint).encoding, FormatEncoding::DepthStencil);
}

TEST(Formats, AreNamedAndSized) {
    for (size_t index = 0; index < kFormatCount; ++index) {
        const auto format = Format(index);
        EXPECT_FALSE(FormatName(format).empty()) << index;
        EXPECT_GT(DescribeFormat(format).bytesPerBlock, 0u) << FormatName(format);
    }
    EXPECT_EQ(FormatName(Format::Etc2Rgb8A1Srgb), "Etc2Rgb8A1Srgb");
}

TEST(Textures, NoDeviceSupportsThemYet) {
    const Ref<Device> device = Device::Create({Backend::Cpu});

    EXPECT_FALSE(device->Supports(Format::Rgba8Unorm, TextureUsage::Sampled));
}

TEST(Textures, UsagesCombineAsFlags) {
    const TextureUsage usage = TextureUsage::Sampled | TextureUsage::CopyDestination;

    EXPECT_TRUE(Includes(usage, TextureUsage::Sampled));
    EXPECT_TRUE(Includes(usage, TextureUsage::Sampled | TextureUsage::CopyDestination));
    EXPECT_FALSE(Includes(usage, TextureUsage::Storage));
    EXPECT_FALSE(Includes(usage, TextureUsage::Sampled | TextureUsage::Storage));
}

} // namespace
} // namespace chrono_compute::device
