// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/device.h"

#include <map>
#include <mutex>
#include <utility>

#include <fmt/format.h>

#include "chrono_compute/device/backends/registry.h"
#include "chrono_compute/device/execution/traffic.h"
#include "chrono_compute/device/memory/allocator.h"
#include "chrono_compute/util/environment.h"
#include "chrono_compute/util/error.h"

namespace chrono_compute::device {
namespace {

constexpr const char* kBackendVariable = "CHRONO_COMPUTE_BACKEND";

std::optional<Backend> ReadBackendChoice() {
    std::vector<util::Choice<std::optional<Backend>>> choices = {{"auto", std::nullopt}};
    for (const backends::BackendEntry& entry : backends::ListBackends()) {
        choices.push_back({BackendName(entry.backend), entry.backend});
    }
    return util::ReadEnvironmentChoice(kBackendVariable, choices).value_or(std::nullopt);
}

AdapterInfo SelectAdapter(const DeviceDesc& desc) {
    const std::optional<Backend> backend = desc.backend ? desc.backend : ReadBackendChoice();
    for (const AdapterInfo& adapter : EnumerateAdapters(backend)) {
        const bool named =
            desc.adapter.empty() || desc.adapter == adapter.alias || desc.adapter == adapter.name;
        if (named && adapter.features.HasAll(desc.required)) {
            return adapter;
        }
    }

    throw util::UnsupportedError(
        fmt::format("no adapter matches backend {}, adapter \"{}\" and the required features",
                    backend ? BackendName(*backend) : "auto", desc.adapter));
}

struct SharedDevices {
    std::mutex mutex;
    std::map<std::pair<Backend, std::string>, Ref<Device>> devices;
};

SharedDevices& GetSharedDevices() {
    static SharedDevices shared;
    return shared;
}

} // namespace

struct Device::State {
    State(AdapterInfo info, Features enabled)
        : adapter(std::move(info)), features(enabled),
          backend(backends::FindBackend(adapter.backend).createDevice(adapter)),
          allocator(*backend) {}

    AdapterInfo adapter;
    Features features;
    std::unique_ptr<backends::BackendDevice> backend;
    Allocator allocator;
    TrafficCounters traffic;
    std::mutex mutex;
    std::map<QueueKind, std::vector<std::unique_ptr<CommandQueue>>> queues;
};

std::vector<AdapterInfo> EnumerateAdapters(std::optional<Backend> backend) {
    std::vector<AdapterInfo> adapters;
    for (const backends::BackendEntry& entry : backends::ListBackends()) {
        if (!backend || entry.backend == *backend) {
            const std::vector<AdapterInfo> found = entry.listAdapters();
            adapters.insert(adapters.end(), found.begin(), found.end());
        }
    }
    return adapters;
}

Ref<Device> Device::Create(const DeviceDesc& desc) {
    return Ref<Device>(new Device(SelectAdapter(desc), desc.withheld));
}

Ref<Device> Device::Get(std::optional<Backend> backend, std::string_view adapter) {
    const AdapterInfo selected = SelectAdapter({backend, std::string(adapter)});

    SharedDevices& shared = GetSharedDevices();
    const std::lock_guard<std::mutex> lock(shared.mutex);
    Ref<Device>& device = shared.devices[{selected.backend, selected.alias}];
    if (!device) {
        device = Ref<Device>(new Device(selected, {}));
    }
    return device;
}

Device::Device(const AdapterInfo& adapter, const Features& withheld)
    : m_state(std::make_unique<State>(adapter, adapter.features.Without(withheld))) {}

Device::~Device() {
    Synchronize();
}

const AdapterInfo& Device::Adapter() const {
    return m_state->adapter;
}

bool Device::Has(Feature feature) const {
    return m_state->features.Has(feature);
}

Ref<Buffer> Device::CreateBuffer(const BufferDesc& desc) {
    const uint64_t limit = m_state->adapter.limits.maxBufferBytes;
    if (desc.bytes > limit) {
        throw util::OutOfMemoryError(
            fmt::format("buffer \"{}\" needs {} bytes, more than the {} a buffer holds on {}",
                        desc.label, desc.bytes, limit, m_state->adapter.name));
    }
    return MakeRef<Buffer>(Ref<Device>(this), desc,
                           m_state->allocator.Allocate(desc.bytes, desc.memory), 0);
}

Ref<Buffer> Device::Borrow(util::Span<std::byte> memory, std::shared_ptr<void> keep,
                           std::string label) {
    if (!Has(Feature::HostMemoryAccess)) {
        throw util::UnsupportedError(
            fmt::format("{} can't borrow host memory", m_state->adapter.name));
    }

    std::shared_ptr<const Allocation> storage = m_state->backend->Borrow(memory, std::move(keep));
    return MakeRef<Buffer>(Ref<Device>(this),
                           BufferDesc{memory.size(), MemoryType::Shared, std::move(label)},
                           std::move(storage), 0);
}

CommandQueue& Device::GetQueue(QueueKind kind) {
    const std::lock_guard<std::mutex> lock(m_state->mutex);
    const std::vector<std::unique_ptr<CommandQueue>>& queues = m_state->queues[kind];
    return queues.empty() ? AddQueue(kind) : *queues.front();
}

CommandQueue& Device::CreateQueue(QueueKind kind) {
    const std::lock_guard<std::mutex> lock(m_state->mutex);
    if (m_state->queues[kind].empty()) {
        AddQueue(kind);
    }
    return AddQueue(kind);
}

void Device::Flush() {
    for (CommandQueue* queue : ListQueues()) {
        queue->Flush();
    }
}

void Device::Synchronize() {
    Flush();
    for (CommandQueue* queue : ListQueues()) {
        queue->WaitIdle();
    }
}

MemoryStats Device::MemoryUsage() const {
    return m_state->allocator.Stats();
}

TrafficStats Device::Traffic() const {
    return m_state->traffic.Read();
}

CommandQueue& Device::AddQueue(QueueKind kind) {
    std::vector<std::unique_ptr<CommandQueue>>& queues = m_state->queues[kind];
    queues.push_back(std::make_unique<CommandQueue>(*this, kind, m_state->backend->CreateQueue(),
                                                    m_state->allocator, m_state->traffic));
    return *queues.back();
}

std::vector<CommandQueue*> Device::ListQueues() const {
    const std::lock_guard<std::mutex> lock(m_state->mutex);
    std::vector<CommandQueue*> listed;
    for (const auto& kind : m_state->queues) {
        for (const std::unique_ptr<CommandQueue>& queue : kind.second) {
            listed.push_back(queue.get());
        }
    }
    return listed;
}

} // namespace chrono_compute::device
