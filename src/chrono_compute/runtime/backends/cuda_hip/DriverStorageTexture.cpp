// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/cuda_hip/DriverStorageTexture.h"

#include <utility>

#include "chrono_compute/runtime/core/Error.h"

namespace chrono_compute {

DriverStorageTexture::DriverStorageTexture(
    std::shared_ptr<const DriverContext> context,
    const DriverTexture& texture
)
    : m_context(std::move(context)),
      m_handles(
          m_context,
          {texture.GetDesc().mip_count * sizeof(uint64_t), MemoryType::DeviceLocal}
      )
{
    if (!HasUsage(texture.GetDesc().usage, TextureUsage::Storage))
        throw ArgumentError("Kernels write only textures made with storage usage");

    std::vector<uint64_t> handles;
    for (uint32_t level = 0; level < texture.GetDesc().mip_count; ++level)
    {
        const DriverResourceDesc array = texture.DescribeLevel(level);
        uint64_t handle = 0;
        m_context->Call(m_context->GetApi().textures->create_surface, &handle, &array);
        handles.push_back(handle);
        m_surfaces.emplace_back(nullptr, [&driver = *m_context, handle](void*) {
            driver.CallOrWarn(driver.GetApi().textures->destroy_surface, handle);
        });
    }
    m_context->Write(m_handles.GetDeviceAddress(), handles.data(), m_handles.GetSize());
}

uint64_t DriverStorageTexture::GetFirstLevelHandle() const
{
    return m_handles.GetDeviceAddress();
}

}  // namespace chrono_compute
