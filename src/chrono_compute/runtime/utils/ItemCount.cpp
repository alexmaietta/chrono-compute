// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/utils/ItemCount.h"

#include <algorithm>
#include <limits>
#include <memory>
#include <utility>

#include "chrono_compute/runtime/backends/IDevice.h"
#include "chrono_compute/runtime/core/Attachments.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/utils/LimitItems.h"

namespace chrono_compute::utils {

namespace {

struct UnlimitedCount {
    explicit UnlimitedCount(IDevice& device)
        : buffer(device.CreateBuffer({sizeof(int32_t), MemoryType::Upload}))
    {
        const int32_t count = std::numeric_limits<int32_t>::max();
        buffer->Write(0, &count, sizeof(count));
    }

    std::unique_ptr<IBuffer> buffer;
};

DevicePointer<int32_t> LocateUnlimitedCount(const Device& device)
{
    const auto count = device.GetAttachments().FindOrCreate<UnlimitedCount>([&] {
        return new UnlimitedCount(device.GetBackend());
    });
    return {count->buffer->GetDeviceAddress()};
}

}  // namespace

ItemCount::ItemCount(int32_t count)
    : m_host_count(count)
{
}

ItemCount::ItemCount(Array<int32_t> count)
    : m_device_count(std::move(count))
{
    if (m_device_count->GetSize() == 0)
        throw ArgumentError("A count on the device needs an array of one element, not none");
}

std::optional<int32_t> ItemCount::GetHostCount() const
{
    return m_device_count ? std::nullopt : std::optional<int32_t>(m_host_count);
}

const std::optional<Array<int32_t>>& ItemCount::GetDeviceCount() const
{
    return m_device_count;
}

ItemLimit LimitItems(const std::optional<ItemCount>& count, size_t available, const Stream& stream)
{
    const int32_t capacity = static_cast<int32_t>(available);
    if (!count)
        return {LocateUnlimitedCount(stream.GetDevice()), capacity, 0};

    if (const std::optional<Array<int32_t>>& device_count = count->GetDeviceCount())
    {
        RequireSameDevice(stream.GetDevice(), device_count->GetDevice());
        return {device_count->GetPtr(), capacity, 0};
    }

    const int32_t host_count = *count->GetHostCount();
    if (host_count < 0 || host_count > capacity)
        throw ArgumentError("Taking {} items needs a count from 0 to {}", host_count, capacity);
    return {LocateUnlimitedCount(stream.GetDevice()), host_count, 0};
}

int32_t ReadItemCount(const ItemLimit& limit)
{
    return std::clamp(*reinterpret_cast<const int32_t*>(limit.count.address), 0, limit.capacity);
}

}  // namespace chrono_compute::utils
