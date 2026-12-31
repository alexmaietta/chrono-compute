// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <deque>
#include <map>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "chrono_compute/runtime/backends/IDevice.h"
#include "chrono_compute/runtime/core/Attachments.h"
#include "chrono_compute/runtime/device/Device.h"
#include "chrono_compute/runtime/device/DeviceHealth.h"
#include "chrono_compute/runtime/device/InternalMemory.h"
#include "chrono_compute/runtime/device/KernelLoader.h"
#include "chrono_compute/runtime/device/KernelReports.h"
#include "chrono_compute/runtime/device/MemoryLedger.h"
#include "chrono_compute/runtime/device/StreamState.h"
#include "chrono_compute/runtime/profiler/ProfileZones.h"

namespace chrono_compute {

struct GpuAnchor {
    std::shared_ptr<ITimestamp> timestamp;
    std::unique_ptr<ICommandList> commands;
    uint64_t mark = 0;
    uint64_t recorded_ns = 0;
    std::optional<uint64_t> time_ns;
};

class GpuClock {
  public:
    GpuClock(IDevice& device, DeviceHealth& health);
    ~GpuClock();

    GpuClock(const GpuClock&) = delete;
    GpuClock& operator=(const GpuClock&) = delete;

    std::shared_ptr<GpuAnchor> GetAnchor();
    bool HasReached(const GpuAnchor& anchor) const;
    uint64_t ReadTime(const ITimestamp& timestamp, GpuAnchor& anchor) const;
    void Synchronize() const;

  private:
    uint64_t EstimateTime(const GpuAnchor& anchor) const;

    IDevice& m_device;
    DeviceHealth& m_health;
    std::unique_ptr<IQueue> m_queue;
    std::shared_ptr<IFence> m_fence;
    uint64_t m_submitted = 0;
    std::deque<std::shared_ptr<GpuAnchor>> m_anchors;
};

struct GpuZone {
    GpuZone(
        const OpenZone& open_zone,
        std::shared_ptr<StreamState> zone_stream,
        std::shared_ptr<ITimestamp> start_timestamp,
        std::shared_ptr<ITimestamp> end_timestamp,
        std::shared_ptr<GpuAnchor> zone_anchor
    );
    ~GpuZone();

    GpuZone(const GpuZone&) = delete;
    GpuZone& operator=(const GpuZone&) = delete;

    OpenZone open;
    std::shared_ptr<StreamState> stream;
    std::shared_ptr<ITimestamp> start;
    std::shared_ptr<ITimestamp> end;
    std::shared_ptr<GpuAnchor> anchor;
    uint64_t end_mark = 0;
    uint64_t frame = 0;
};

class GpuZoneRecorder {
  public:
    GpuZoneRecorder(
        std::string device_alias,
        std::shared_ptr<IDevice> device,
        std::shared_ptr<DeviceHealth> health
    );
    ~GpuZoneRecorder();

    GpuZoneRecorder(const GpuZoneRecorder&) = delete;
    GpuZoneRecorder& operator=(const GpuZoneRecorder&) = delete;

    std::unique_ptr<GpuZone> Open(
        const ProfileName& name,
        const std::shared_ptr<StreamState>& stream
    );
    void Close(std::unique_ptr<GpuZone> zone);
    void Collect();
    void Finish();

  private:
    using StreamHandle = std::weak_ptr<StreamState>;

    TrackState& ResolveTrack(const std::shared_ptr<StreamState>& stream);
    std::shared_ptr<ITimestamp> TakeTimestamp();
    void FinishPending();
    void PublishFinished();
    void Publish(GpuZone& zone, const GpuClock& clock);

    const std::string m_alias;
    std::shared_ptr<IDevice> m_device;
    std::shared_ptr<DeviceHealth> m_health;
    std::mutex m_mutex;
    std::optional<GpuClock> m_clock;
    std::map<StreamHandle, TrackState*, std::owner_less<StreamHandle>> m_tracks;
    uint32_t m_stream_count = 0;
    std::map<uint32_t, std::deque<std::unique_ptr<GpuZone>>> m_pending;
    std::vector<std::shared_ptr<ITimestamp>> m_unused;
};

struct DeviceState {
    static std::shared_ptr<DeviceState> Create(
        const std::string& alias,
        std::shared_ptr<IDevice> backend
    );

    std::vector<std::shared_ptr<StreamState>> ListStreams() const;
    void AddStream(const std::shared_ptr<StreamState>& stream);
    std::shared_ptr<StreamState> GetCurrentStream() const;
    void SetCurrentStream(const std::shared_ptr<StreamState>& stream);
    DeviceConfig GetConfig() const;
    void SetConfig(const DeviceConfig& config);

    std::string alias;
    std::shared_ptr<IDevice> backend;
    Attachments attachments;
    std::shared_ptr<DeviceHealth> health;
    std::shared_ptr<MemoryLedger> memory;
    std::shared_ptr<InternalMemory> internal_memory;
    std::shared_ptr<KernelReports> reports;
    KernelLoader kernels;
    std::shared_ptr<StreamState> stream;
    GpuZoneRecorder gpu_zones;

  private:
    DeviceState(std::string device_alias, std::shared_ptr<IDevice> backend_device);
    ~DeviceState() = default;

    void Finish();

    mutable std::mutex m_mutex;
    DeviceConfig m_config;
    std::vector<std::weak_ptr<StreamState>> m_streams;
    std::unordered_map<std::thread::id, std::shared_ptr<StreamState>> m_thread_streams;
};

struct EventMark {
    std::shared_ptr<StreamState> stream;
    uint64_t value;
};

struct ReadbackState {
    EventMark mark;
    std::shared_ptr<const IBuffer> staged;
    size_t size;
};

struct EventState {
    explicit EventState(Device event_device);

    std::optional<EventMark> GetMark() const;
    void SetMark(EventMark recorded);

    Device device;
    std::unique_ptr<ITimestamp> timestamp;

  private:
    mutable std::mutex m_mutex;
    std::optional<EventMark> m_mark;
};

struct GraphState {
    Device device;
    CapturedCommands commands;
};

}  // namespace chrono_compute
