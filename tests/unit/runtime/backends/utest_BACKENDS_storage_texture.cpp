// SPDX-License-Identifier: BSD-3-Clause

#include <memory>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/backends/IDevice.h"
#include "chrono_compute/runtime/backends/IStorageTexture.h"
#include "chrono_compute/runtime/core/Error.h"
#include "support/DeviceTest.h"

using namespace chrono_compute;

using BACKENDS_storage_texture = HardwareTextureTest;

namespace {

std::unique_ptr<ITexture> CreateTexture(IDevice& backend, TextureUsage usage)
{
    constexpr uint32_t side = 8;
    return backend.CreateTexture(
        {TextureDimension::Texture2D, side, side, 1, 1, 1, TextureFormat::R32Float, usage}
    );
}

}  // namespace

TEST_F(BACKENDS_storage_texture, refuses_textures_made_without_storage)
{
    IDevice& backend = GetDevice().GetBackend();
    const std::unique_ptr<ITexture> texture = CreateTexture(backend, TextureUsage::Sampled);

    EXPECT_THROW(backend.CreateStorageTexture(*texture), ArgumentError);
}
