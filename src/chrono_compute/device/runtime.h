// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>
#include <string>
#include <vector>

#include "chrono_compute/device/device.h"
#include "chrono_compute/device/execution/graph.h"
#include "chrono_compute/device/execution/launch.h"
#include "chrono_compute/device/execution/operation.h"
#include "chrono_compute/device/execution/queue.h"
#include "chrono_compute/device/memory/buffer.h"
#include "chrono_compute/device/programs/entry_point.h"
#include "chrono_compute/device/ref.h"
#include "chrono_compute/device_export.h"
#include "chrono_compute/util/span.h"

namespace chrono_compute::device {

CHRONO_COMPUTE_DEVICE_API Device& CurrentDevice();

CHRONO_COMPUTE_DEVICE_API void SetDevice(Ref<Device> device);

CHRONO_COMPUTE_DEVICE_API CommandQueue& CurrentQueue();

CHRONO_COMPUTE_DEVICE_API CommandQueue& SelectQueue(const BufferRange& range);

class CHRONO_COMPUTE_DEVICE_API ThreadScope {
  public:
    ThreadScope(const ThreadScope&) = delete;
    ThreadScope& operator=(const ThreadScope&) = delete;

  protected:
    ThreadScope();
    ~ThreadScope();

  private:
    Ref<Device> m_previousDevice;
    std::optional<std::reference_wrapper<CommandQueue>> m_previousQueue;
};

class CHRONO_COMPUTE_DEVICE_API ScopedDevice : private ThreadScope {
  public:
    explicit ScopedDevice(Ref<Device> device);
};

class CHRONO_COMPUTE_DEVICE_API ScopedQueue : private ThreadScope {
  public:
    explicit ScopedQueue(CommandQueue& queue);
};

CHRONO_COMPUTE_DEVICE_API Ref<Buffer> CreateBuffer(uint64_t bytes, std::string label = {});

CHRONO_COMPUTE_DEVICE_API Ref<Buffer> CreateBuffer(util::Span<const std::byte> bytes,
                                                   std::string label = {});

CHRONO_COMPUTE_DEVICE_API Ref<Buffer>
Borrow(util::Span<std::byte> memory, std::shared_ptr<void> keep = {}, std::string label = {});

CHRONO_COMPUTE_DEVICE_API Operation Write(const BufferRange& destination,
                                          util::Span<const std::byte> bytes);

CHRONO_COMPUTE_DEVICE_API Operation Copy(const BufferRange& destination, const BufferRange& source);

CHRONO_COMPUTE_DEVICE_API Operation Fill(const BufferRange& destination, uint32_t value);

CHRONO_COMPUTE_DEVICE_API BufferRange Upload(util::Span<const std::byte> bytes);

CHRONO_COMPUTE_DEVICE_API Download ReadAsync(const BufferRange& source);

CHRONO_COMPUTE_DEVICE_API Operation ReadAsync(const BufferRange& source,
                                              util::Span<std::byte> destination);

template <class T = std::byte> std::vector<T> Read(const BufferRange& source) {
    return ReadAsync(source).Values<T>();
}

CHRONO_COMPUTE_DEVICE_API Operation Launch(const EntryPointInfo& entry, const Extent& extent,
                                           util::Span<const std::byte> params);

template <class P>
Operation Launch(const EntryPoint<P>& entry, const Extent& extent,
                 const typename EntryPoint<P>::Params& params) {
    return Launch(entry, extent, AsParamBytes(params));
}

inline Operation Launch(const EntryPoint<NoParams>& entry, const Extent& extent) {
    return Launch(entry, extent, NoParams{});
}

CHRONO_COMPUTE_DEVICE_API Operation Launch(const Graph& graph);

CHRONO_COMPUTE_DEVICE_API Ref<Graph> Capture(const std::function<void()>& record);

CHRONO_COMPUTE_DEVICE_API void Follow(const Operation& operation);

CHRONO_COMPUTE_DEVICE_API Operation Mark();

CHRONO_COMPUTE_DEVICE_API Operation Flush();

CHRONO_COMPUTE_DEVICE_API void Synchronize();

} // namespace chrono_compute::device
