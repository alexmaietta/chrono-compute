// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/device.h"

#include <map>
#include <mutex>
#include <utility>

#include <fmt/format.h>

#include "chrono_compute/device/backends/registry.h"
#include "chrono_compute/device/execution/resource_initializer.h"
#include "chrono_compute/device/execution/services.h"
#include "chrono_compute/device/execution/sinks.h"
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
    State(AdapterInfo info, const DeviceDesc& desc)
        : adapter(std::move(info)), features(adapter.features.Without(desc.withheld)),
          determinism(desc.determinism),
          backend(backends::FindBackend(adapter.backend).createDevice(adapter, health)),
          allocator(*backend),
          kernels(*backend, backends::FindBackend(adapter.backend), desc.determinism),
          initializer(backend->CreateQueue(QueueKind::Copy), features) {}

    AdapterInfo adapter;
    Features features;
    Determinism determinism;
    DeviceHealth health;
    std::unique_ptr<backends::BackendDevice> backend;
    Allocator allocator;
    KernelCache kernels;
    TrafficCounters traffic;
    ResourceInitializer initializer;
    DeviceServices services{allocator, kernels, traffic, initializer, health};
    std::mutex mutex;
    std::map<QueueKind, std::vector<std::shared_ptr<CommandQueue>>> queues;
};

std::vector<Backend> ListBackends() {
    std::vector<Backend> listed;
    for (const backends::BackendEntry& entry : backends::ListBackends()) {
        listed.push_back(entry.backend);
    }
    return listed;
}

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
    return Ref<Device>(new Device(SelectAdapter(desc), desc));
}

Ref<Device> Device::Get(std::optional<Backend> backend, std::string_view adapter) {
    DeviceDesc desc;
    desc.backend = backend;
    desc.adapter = adapter;
    const AdapterInfo selected = SelectAdapter(desc);

    SharedDevices& shared = GetSharedDevices();
    const std::lock_guard<std::mutex> lock(shared.mutex);
    Ref<Device>& device = shared.devices[{selected.backend, selected.alias}];
    if (!device) {
        device = Ref<Device>(new Device(selected, desc));
    }
    return device;
}

Device::Device(const AdapterInfo& adapter, const DeviceDesc& desc)
    : m_state(std::make_unique<State>(adapter, desc)) {}

Device::~Device() {
    for (CommandQueue* queue : ListQueues()) {
        try {
            queue->WaitIdle();
        } catch (const util::DeviceLostError&) {
            continue;
        }
    }
}

const AdapterInfo& Device::Adapter() const {
    return m_state->adapter;
}

bool Device::Has(Feature feature) const {
    return m_state->features.Has(feature);
}

Determinism Device::GetDeterminism() const {
    return m_state->determinism;
}

Ref<Buffer> Device::CreateBuffer(const BufferDesc& desc) {
    const uint64_t limit = m_state->adapter.limits.maxBufferBytes;
    if (desc.bytes > limit) {
        throw util::OutOfMemoryError(
            fmt::format("buffer \"{}\" needs {} bytes, more than the {} a buffer holds on {}",
                        desc.label, desc.bytes, limit, m_state->adapter.name));
    }

    std::shared_ptr<const Allocation> allocation =
        m_state->allocator.Allocate(desc.bytes, desc.memory);
    m_state->initializer.Zero(allocation);
    return MakeRef<Buffer>(Ref<Device>(this), desc, std::move(allocation), 0);
}

Ref<Buffer> Device::CreateBuffer(util::Span<const std::byte> contents, std::string label) {
    Ref<Buffer> buffer = CreateBuffer({contents.size(), MemoryType::Device, std::move(label)});
    GetQueue().Write(buffer->All(), contents);
    return buffer;
}

Ref<Buffer> Device::Borrow(util::Span<std::byte> memory, std::shared_ptr<void> keep,
                           std::string label) {
    if (!Has(Feature::HostMemoryImport)) {
        throw util::UnsupportedError(
            fmt::format("{} can't borrow host memory", m_state->adapter.name));
    }

    return m_state->allocator.Borrow(*this, memory, std::move(keep), std::move(label));
}

CommandQueue& Device::GetQueue(QueueKind kind) {
    const std::lock_guard<std::mutex> lock(m_state->mutex);
    const std::vector<std::shared_ptr<CommandQueue>>& queues = m_state->queues[kind];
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
    auto sink = std::make_unique<QueueSink>(m_state->backend->CreateQueue(kind),
                                            m_state->initializer, m_state->traffic);
    const std::shared_ptr<CommandQueue> queue(
        new CommandQueue(*this, kind, std::move(sink), m_state->services));
    m_state->queues[kind].push_back(queue);
    return *queue;
}

std::vector<CommandQueue*> Device::ListQueues() const {
    const std::lock_guard<std::mutex> lock(m_state->mutex);
    std::vector<CommandQueue*> listed;
    for (const auto& kind : m_state->queues) {
        for (const std::shared_ptr<CommandQueue>& queue : kind.second) {
            listed.push_back(queue.get());
        }
    }
    return listed;
}

} // namespace chrono_compute::device
