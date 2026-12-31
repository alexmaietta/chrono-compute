// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/device/Device.h"

#include <algorithm>
#include <cmath>
#include <cstddef>
#include <iomanip>
#include <map>
#include <mutex>
#include <numeric>
#include <sstream>
#include <utility>

#include "chrono_compute/runtime/backends/BackendRegistry.h"
#include "chrono_compute/runtime/core/BuildInfo.h"
#include "chrono_compute/runtime/core/DiskCache.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/core/Logger.h"
#include "chrono_compute/runtime/core/Stopwatch.h"
#include "chrono_compute/runtime/device/DeviceState.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/profiler/Nvtx.h"
#include "chrono_compute/runtime/profiler/Roctx.h"

namespace chrono_compute {

namespace {

struct LiveDevices {
    std::mutex mutex;
    std::map<std::string, std::weak_ptr<DeviceState>> states;
};

LiveDevices& GetLiveDevices()
{
    static LiveDevices devices;
    return devices;
}

std::optional<std::string>& GetCurrentAlias()
{
    thread_local std::optional<std::string> alias;
    return alias;
}

std::string FormatDeviceLine(const std::string& alias)
{
    constexpr int alias_width = 10;
    constexpr double bytes_per_gib = 1024.0 * 1024.0 * 1024.0;
    const DeviceInfo& info = DescribeBackendDevice(alias);

    std::ostringstream line;
    line << std::left << std::setw(alias_width) << ('"' + alias + '"') << " : \"" << info.name
         << "\" (" << std::llround(info.total_memory / bytes_per_gib) << " GiB"
         << (info.is_cpu ? ", cpu" : "") << ")";
    return line.str();
}

void LogGreeting()
{
    const BuildInfo& build = GetBuildInfo();

    std::ostringstream greeting;
    greeting << "chrono_compute " << build.full_version << " initialized:\n";
    greeting << "   Git commit: " << build.commit << "\n";
    greeting << "   Devices:\n";
    for (const std::string& alias : ListBackendDevices())
        greeting << "     " << FormatDeviceLine(alias) << "\n";
    greeting << "   Cache:\n";
    greeting << "     " << GetCacheDirectory().u8string();

    LogInfo("{}", greeting.str());
}

void StartUp()
{
    static std::once_flag start_up;
    std::call_once(start_up, [] {
        LogGreeting();
        AttachNvtx();
        AttachRoctx();
    });
}

std::shared_ptr<DeviceState> CreateDeviceState(const std::string& alias)
{
    StartUp();
    const Stopwatch stopwatch;
    std::shared_ptr<DeviceState> state = DeviceState::Create(alias, CreateBackendDevice(alias));
    LogInfo("Device '{}' creation took {}", alias, stopwatch.FormatElapsed());
    return state;
}

}  // namespace

std::shared_ptr<DeviceState> DeviceState::Create(
    const std::string& alias,
    std::shared_ptr<IDevice> backend
)
{
    const auto release = [](DeviceState* state) {
        try
        {
            state->Finish();
        }
        catch (const Error& error)
        {
            LogWarning("Device '{}' was left unfreed, {}", state->alias, error.what());
            return;
        }
        delete state;
    };
    return {new DeviceState(alias, std::move(backend)), release};
}

DeviceState::DeviceState(std::string device_alias, std::shared_ptr<IDevice> backend_device)
    : alias(std::move(device_alias)),
      backend(std::move(backend_device)),
      health(std::make_shared<DeviceHealth>()),
      memory(std::make_shared<MemoryLedger>()),
      internal_memory(std::make_shared<InternalMemory>(*backend)),
      reports(std::make_shared<KernelReports>(*backend, *internal_memory)),
      kernels(alias, *backend, *reports),
      stream(
          StreamState::Create(
              *this,
              backend->CreateQueue({QueueKind::Compute, 0, QueueAccess::Shared})
          )
      ),
      gpu_zones(alias, backend, health)
{
    AddStream(stream);
}

void DeviceState::Finish()
{
    for (const std::shared_ptr<StreamState>& live : ListStreams())
        live->Finish();
    gpu_zones.Finish();
}

std::vector<std::shared_ptr<StreamState>> DeviceState::ListStreams() const
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    std::vector<std::shared_ptr<StreamState>> live;
    for (const std::weak_ptr<StreamState>& handle : m_streams)
    {
        if (std::shared_ptr<StreamState> state = handle.lock())
            live.push_back(std::move(state));
    }
    return live;
}

void DeviceState::AddStream(const std::shared_ptr<StreamState>& state)
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    const auto is_gone = [](const std::weak_ptr<StreamState>& handle) { return handle.expired(); };
    m_streams.erase(std::remove_if(m_streams.begin(), m_streams.end(), is_gone), m_streams.end());
    m_streams.push_back(state);
}

std::shared_ptr<StreamState> DeviceState::GetCurrentStream() const
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    const auto found = m_thread_streams.find(std::this_thread::get_id());
    return found == m_thread_streams.end() ? stream : found->second;
}

void DeviceState::SetCurrentStream(const std::shared_ptr<StreamState>& current)
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    if (current == stream)
        m_thread_streams.erase(std::this_thread::get_id());
    else
        m_thread_streams[std::this_thread::get_id()] = current;
}

DeviceConfig DeviceState::GetConfig() const
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    return m_config;
}

void DeviceState::SetConfig(const DeviceConfig& config)
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    m_config = config;
    memory->SetBudget(config.memory_budget);
}

Device::Device(std::shared_ptr<DeviceState> state)
    : m_state(std::move(state))
{
}

const std::string& Device::GetName() const
{
    return m_state->backend->GetInfo().name;
}

const std::string& Device::GetAlias() const
{
    return m_state->alias;
}

BackendKind Device::GetBackendKind() const
{
    return m_state->backend->GetInfo().backend_kind;
}

bool Device::IsCpu() const
{
    return m_state->backend->GetInfo().is_cpu;
}

bool Device::IsLost() const
{
    return m_state->health->IsLost();
}

bool Device::SupportsRayTracing() const
{
    return m_state->backend->GetInfo().supports_ray_tracing;
}

bool Device::SupportsHardwareTextures() const
{
    return m_state->backend->GetInfo().has_texture_hardware;
}

bool Device::IsOnSameGpu(const Device& other) const
{
    const std::optional<PciAddress>& address = m_state->backend->GetInfo().pci_address;
    const bool has_same_address =
        address && address == other.m_state->backend->GetInfo().pci_address;
    return *this == other || has_same_address;
}

bool Device::SharesMemory(const Device& other) const
{
    const bool can_share = m_state->backend->GetInfo().shares_memory &&
                           other.m_state->backend->GetInfo().shares_memory;
    return can_share && IsOnSameGpu(other);
}

size_t Device::GetTotalMemory() const
{
    return m_state->backend->GetInfo().total_memory;
}

size_t Device::GetFreeMemory() const
{
    return m_state->backend->GetFreeMemory();
}

MemoryReport Device::GetMemoryReport() const
{
    MemoryReport report = m_state->memory->Report();
    report.device_alias = GetAlias();
    report.total_memory = GetTotalMemory();
    report.free_memory = GetFreeMemory();
    report.pools = m_state->backend->MeasureMemoryPools();

    MemoryReport internal = m_state->internal_memory->Report();
    report.internal_memory = internal.used_memory;
    report.internal_uses = std::move(internal.uses);

    if (std::optional<std::vector<MemoryUse>> uses = m_state->backend->ListDriverMemory())
    {
        report.driver_memory = std::accumulate(
            uses->begin(), uses->end(), size_t(0), [](size_t total, const MemoryUse& use) {
                return total + use.size;
            }
        );
        report.driver_uses = std::move(*uses);
    }
    return report;
}

void Device::RequireMemory(size_t size) const
{
    m_state->memory->RequireRoom(size);
}

std::shared_ptr<const void> Device::RecordMemory(size_t size) const
{
    return m_state->memory->Record(size);
}

DeviceConfig Device::GetConfig() const
{
    return m_state->GetConfig();
}

void Device::SetConfig(const DeviceConfig& config) const
{
    if (config.max_records_per_thread <= 0)
        throw ArgumentError(
            "Deterministic launches need room for at least one record per thread, not {}",
            config.max_records_per_thread
        );
    m_state->SetConfig(config);
}

Stream Device::GetStream() const
{
    return Stream(*this, m_state->GetCurrentStream());
}

void Device::SetStream(const Stream& stream) const
{
    RequireSameDevice(*this, stream.GetDevice());
    m_state->SetCurrentStream(stream.m_state);
}

IDevice& Device::GetBackend() const
{
    return *m_state->backend;
}

Attachments& Device::GetAttachments() const
{
    return m_state->attachments;
}

const IKernel& Device::LoadKernel(const KernelCode& code) const
{
    return m_state->kernels.Load(code);
}

KernelLoad Device::LoadKernels(const std::vector<KernelRequest>& requests) const
{
    KernelLoader& loader = m_state->kernels;
    const auto preload = [&loader](const auto& code) { return loader.Preload(code); };
    std::vector<LoadedKernel> kernels;
    for (const KernelRequest& request : requests)
        kernels.push_back(std::visit(preload, request));
    return {m_state, std::move(kernels)};
}

KernelProgress Device::GetKernelProgress() const
{
    return m_state->kernels.GetProgress();
}

void Device::Synchronize() const
{
    for (const std::shared_ptr<StreamState>& stream : m_state->ListStreams())
        stream->Synchronize();
}

std::vector<FenceMark> Device::MarkStreams() const
{
    std::vector<FenceMark> marks;
    for (const std::shared_ptr<StreamState>& stream : m_state->ListStreams())
        marks.push_back(stream->MarkFence());
    return marks;
}

void Device::RetireResource(std::shared_ptr<const void> resource) const
{
    for (const std::shared_ptr<StreamState>& stream : m_state->ListStreams())
        stream->Retire(resource);
}

void Device::ReleaseRetired() const
{
    for (const std::shared_ptr<StreamState>& stream : m_state->ListStreams())
    {
        if (!stream->IsCapturing())
            stream->Synchronize();
    }
}

bool Device::operator==(const Device& other) const
{
    return m_state == other.m_state;
}

bool Device::operator!=(const Device& other) const
{
    return m_state != other.m_state;
}

ScopedDevice::ScopedDevice(const Device& device)
    : m_previous_alias(GetCurrentAlias())
{
    SetDevice(device);
}

ScopedDevice::~ScopedDevice()
{
    GetCurrentAlias() = m_previous_alias;
}

std::vector<Device> GetDevices()
{
    std::vector<Device> devices;
    for (const std::string& alias : ListBackendDevices())
        devices.push_back(GetDevice(alias));
    return devices;
}

Device GetDevice()
{
    const std::optional<std::string>& current = GetCurrentAlias();
    return GetDevice(current ? *current : ChoosePreferredBackendDevice());
}

Device GetDevice(const std::string& alias)
{
    const std::string resolved = ResolveDeviceAlias(alias);
    LiveDevices& live = GetLiveDevices();
    const std::lock_guard<std::mutex> lock(live.mutex);
    std::weak_ptr<DeviceState>& handle = live.states[resolved];
    std::shared_ptr<DeviceState> state = handle.lock();
    if (!state)
    {
        state = CreateDeviceState(resolved);
        handle = state;
    }
    return Device(state);
}

Device RegisterDevice(const std::string& alias, std::unique_ptr<IDevice> backend)
{
    StartUp();
    const std::vector<std::string>& listed = ListBackendDevices();
    const bool names_listed_device =
        std::find(listed.begin(), listed.end(), ResolveDeviceAlias(alias)) != listed.end();

    LiveDevices& live = GetLiveDevices();
    const std::lock_guard<std::mutex> lock(live.mutex);
    std::weak_ptr<DeviceState>& handle = live.states[alias];
    if (names_listed_device || !handle.expired())
        throw ArgumentError("{} already names a device", alias);

    std::shared_ptr<DeviceState> state = DeviceState::Create(alias, std::move(backend));
    handle = state;
    return Device(state);
}

void SetDevice(const Device& device)
{
    GetCurrentAlias() = device.GetAlias();
}

void Synchronize()
{
    std::vector<Device> devices;
    {
        LiveDevices& live = GetLiveDevices();
        const std::lock_guard<std::mutex> lock(live.mutex);
        for (const auto& [alias, handle] : live.states)
        {
            if (std::shared_ptr<DeviceState> state = handle.lock())
                devices.push_back(Device(std::move(state)));
        }
    }

    for (const Device& device : devices)
        device.Synchronize();
}

void RequireSameDevice(const Device& expected, const Device& given)
{
    if (expected != given)
        throw ArgumentError(
            "The work belongs to {} but was given {}", expected.GetAlias(), given.GetAlias()
        );
}

}  // namespace chrono_compute
