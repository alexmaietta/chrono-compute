// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <chrono>
#include <cstddef>
#include <cstdint>
#include <functional>
#include <memory>
#include <optional>

#include "chrono_compute/device/execution/access.h"
#include "chrono_compute/device/execution/extension.h"
#include "chrono_compute/device/execution/graph.h"
#include "chrono_compute/device/execution/launch.h"
#include "chrono_compute/device/execution/operation.h"
#include "chrono_compute/device/execution/timeline.h"
#include "chrono_compute/device/memory/buffer.h"
#include "chrono_compute/device/memory/texture.h"
#include "chrono_compute/device/programs/entry_point.h"
#include "chrono_compute/device_export.h"
#include "chrono_compute/util/span.h"

namespace chrono_compute::device {

struct DeviceServices;
class SubmissionSink;

namespace backends {
struct TimelinePoint;
} // namespace backends

struct TrafficStats {
    uint64_t uploadedBytes = 0;
    uint64_t downloadedBytes = 0;
    uint64_t copiedBytes = 0;
    uint64_t barriers = 0;
};

class CHRONO_COMPUTE_DEVICE_API CommandQueue : public std::enable_shared_from_this<CommandQueue> {
  public:
    CommandQueue(const CommandQueue&) = delete;
    CommandQueue& operator=(const CommandQueue&) = delete;
    ~CommandQueue();

    Device& GetDevice() const;
    QueueKind Kind() const;

    Operation Write(const BufferRange& destination, util::Span<const std::byte> bytes);
    Operation Copy(const BufferRange& destination, const BufferRange& source);
    Operation Fill(const BufferRange& destination, uint32_t value);
    BufferRange Upload(util::Span<const std::byte> bytes);
    BufferRange Scratch(uint64_t bytes);
    Download ReadAsync(const BufferRange& source);
    Download ReadAsync(util::Span<const BufferRange> sources);
    Operation ReadAsync(const BufferRange& source, util::Span<std::byte> destination);

    Operation Write(const Texture& destination, const TextureRegion& region,
                    util::Span<const std::byte> bytes);
    Download ReadAsync(const Texture& source, const TextureRegion& region);
    Operation Copy(const Texture& destination, const TextureRegion& to, const Texture& source,
                   const TextureRegion& from);
    Operation Copy(const Texture& destination, const TextureRegion& to, const BufferRange& source);
    Operation Copy(const BufferRange& destination, const Texture& source,
                   const TextureRegion& from);
    Operation GenerateMips(const Texture& texture);

    Operation Launch(const EntryPointInfo& entry, const Extent& extent,
                     util::Span<const std::byte> params);

    template <class P>
    Operation Launch(const EntryPoint<P>& entry, const Extent& extent,
                     const typename EntryPoint<P>::Params& params) {
        return Launch(entry, extent, AsParamBytes(params));
    }

    Operation Launch(const EntryPoint<NoParams>& entry, const Extent& extent) {
        return Launch(entry, extent, NoParams{});
    }

    Operation Launch(const EntryPointInfo& entry, const Extent& extent,
                     util::Span<const std::byte> params, util::Span<const Access> accesses);

    template <class P>
    Operation Launch(const EntryPoint<P>& entry, const Extent& extent,
                     const typename EntryPoint<P>::Params& params,
                     util::Span<const Access> accesses) {
        return Launch(entry, extent, AsParamBytes(params), accesses);
    }

    Operation Record(const ExtensionCommandRecord& record);

    Operation Launch(const Graph& graph);
    Ref<Graph> Capture(const std::function<void(CommandQueue&)>& record);

    void Follow(const Operation& operation);
    Operation Mark();
    Operation Flush();
    void Wait(uint64_t value);
    void WaitIdle();
    uint64_t Submitted() const;
    uint64_t Completed();

    void Wait(Timeline& timeline, uint64_t value);
    void Signal(Timeline& timeline, uint64_t value);

    int64_t NativeStream() const;
    void FollowStream(int64_t stream);
    void MakeStreamWait(const Operation& operation, int64_t stream);

    std::optional<std::chrono::nanoseconds> GpuTime(const Operation& operation) const;

  private:
    friend class Device;
    struct State;

    CommandQueue(Device& device, QueueKind kind, std::unique_ptr<SubmissionSink> sink,
                 const DeviceServices& services);

    void RequireOwned(const BufferRange& range) const;
    backends::TimelinePoint FlushThrough(uint64_t value);

    Device& m_device;
    QueueKind m_kind;
    std::unique_ptr<State> m_state;
};

} // namespace chrono_compute::device
