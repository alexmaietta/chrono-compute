// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/native/vulkan.h"

#include "chrono_compute/util/error.h"

namespace chrono_compute::device::vulkan {

DeviceHandles GetHandles(const Device&) {
    util::ThrowUnimplemented("vulkan::GetHandles");
}

BufferHandle GetBufferHandle(const BufferRange&) {
    util::ThrowUnimplemented("vulkan::GetBufferHandle");
}

ImageHandle GetImageHandle(const Texture&) {
    util::ThrowUnimplemented("vulkan::GetImageHandle");
}

Bindings DescribeBindings(const Device&) {
    util::ThrowUnimplemented("vulkan::DescribeBindings");
}

void RunExclusive(CommandQueue&, const std::function<void(uint64_t)>&) {
    util::ThrowUnimplemented("vulkan::RunExclusive");
}

Ref<Texture> ImportImage(Device&, uint64_t, const TextureDesc&, const TextureHandoff&) {
    util::ThrowUnimplemented("vulkan::ImportImage");
}

Operation ReleaseImage(CommandQueue&, const Texture&, const TextureHandoff&) {
    util::ThrowUnimplemented("vulkan::ReleaseImage");
}

int32_t Present(CommandQueue&, uint64_t) {
    util::ThrowUnimplemented("vulkan::Present");
}

uint64_t GetCommandBuffer(BackendRecording&) {
    util::ThrowUnimplemented("vulkan::GetCommandBuffer");
}

} // namespace chrono_compute::device::vulkan
