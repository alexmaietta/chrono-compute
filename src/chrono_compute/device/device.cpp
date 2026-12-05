// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/device.h"

#include <algorithm>
#include <iterator>
#include <map>
#include <mutex>
#include <utility>

#include <fmt/format.h>
#include <fmt/ranges.h>

#include "chrono_compute/device/backends/registry.h"
#include "chrono_compute/device/execution/resource_initializer.h"
#include "chrono_compute/device/execution/services.h"
#include "chrono_compute/device/execution/sinks.h"
#include "chrono_compute/device/memory/allocator.h"
#include "chrono_compute/device/memory/buffer_access.h"
#include "chrono_compute/util/environment.h"
#include "chrono_compute/util/error.h"

namespace chrono_compute::device {
namespace {

constexpr const char* kBackendVariable = "CHRONO_COMPUTE_BACKEND";
constexpr const char* kAdapterVariable = "CHRONO_COMPUTE_ADAPTER";
constexpr AdapterType kPreferredTypes[] = {AdapterType::Discrete, AdapterType::Integrated,
                                           AdapterType::Virtual, AdapterType::Unknown,
                                           AdapterType::Cpu};

std::optional<Backend> ReadBackendChoice() {
    std::vector<util::Choice<std::optional<Backend>>> choices = {{"auto", std::nullopt}};
    for (const backends::BackendProvider& provider : backends::ListProviders()) {
        choices.push_back({BackendName(provider.Kind()), provider.Kind()});
    }
    return util::ReadEnvironmentChoice(kBackendVariable, choices).value_or(std::nullopt);
}

std::optional<AdapterInfo> ReadAdapterChoice() {
    const std::string chosen = util::ReadEnvironmentVariable(kAdapterVariable);
    if (chosen.empty()) {
        return std::nullopt;
    }

    std::vector<std::string> aliases;
    for (const AdapterInfo& adapter : EnumerateAdapters(std::nullopt)) {
        if (chosen == adapter.alias || chosen == adapter.name) {
            return adapter;
        }
        aliases.push_back(adapter.alias);
    }
    throw util::Error(fmt::format("{} is \"{}\"; it may be {}", kAdapterVariable, chosen,
                                  fmt::join(aliases, ", ")));
}

std::string ChooseAdapterName(const DeviceDesc& desc, std::optional<Backend> backend) {
    if (!desc.adapter.empty()) {
        return std::string(desc.adapter);
    }

    const std::optional<AdapterInfo> chosen = ReadAdapterChoice();
    const bool onBackend = chosen && (!backend || chosen->backend == *backend);
    return onBackend ? chosen->alias : std::string();
}

size_t RankType(AdapterType type) {
    return size_t(std::find(std::begin(kPreferredTypes), std::end(kPreferredTypes), type) -
                  std::begin(kPreferredTypes));
}

AdapterInfo SelectAdapter(const DeviceDesc& desc) {
    const std::optional<Backend> backend = desc.backend ? desc.backend : ReadBackendChoice();
    const std::string name = ChooseAdapterName(desc, backend);
    std::optional<AdapterInfo> best;
    for (const AdapterInfo& adapter : EnumerateAdapters(backend)) {
        const bool named = name.empty() || name == adapter.alias || name == adapter.name;
        const bool better = !best || RankType(adapter.type) < RankType(best->type);
        if (named && adapter.features.HasAll(desc.required) && better) {
            best = adapter;
        }
    }

    if (!best) {
        throw util::UnsupportedError(
            fmt::format("no adapter matches backend {}, adapter \"{}\" and the required features",
                        backend ? BackendName(*backend) : "auto", name));
    }
    return *best;
}

struct SharedDevices {
    std::mutex mutex;
    std::map<std::pair<Backend, std::string>, Ref<Device>> devices;
};

SharedDevices& GetSharedDevices() {
    static SharedDevices& outlivesEveryBackendLibrary = *new SharedDevices;
    return outlivesEveryBackendLibrary;
}

} // namespace

struct Device::State {
    State(AdapterInfo info, const DeviceDesc& desc)
        : adapter(std::move(info)), features(adapter.features.Without(desc.withheld)),
          determinism(desc.determinism), provider(backends::FindProvider(adapter.backend)),
          backend(provider.CreateDevice(adapter, health)),
          allocator(*backend, adapter.addressSpace), kernels(*backend, provider, desc.determinism),
          initializer(backend->CreateQueue(QueueKind::Copy), features) {}

    AdapterInfo adapter;
    Features features;
    Determinism determinism;
    const backends::BackendProvider& provider;
    Health health;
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
    for (const backends::BackendProvider& provider : backends::ListProviders()) {
        listed.push_back(provider.Kind());
    }
    return listed;
}

std::vector<AdapterInfo> EnumerateAdapters(std::optional<Backend> backend) {
    std::vector<AdapterInfo> adapters;
    for (const backends::BackendProvider& provider : backends::ListProviders()) {
        if (!backend || provider.Kind() == *backend) {
            const std::vector<AdapterInfo> found = provider.ListAdapters();
            adapters.insert(adapters.end(), found.begin(), found.end());
        }
    }
    return adapters;
}

Adoption::~Adoption() = default;

Ref<Device> Device::Create(const DeviceDesc& desc) {
    if (desc.adoption) {
        util::ThrowUnimplemented("device adoption");
    }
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
    if (desc.exportable) {
        util::ThrowUnimplemented("exportable buffers");
    }
    const uint64_t limit = m_state->adapter.limits.maxBufferBytes;
    if (desc.bytes > limit) {
        throw util::OutOfMemoryError(
            fmt::format("buffer \"{}\" needs {} bytes, more than the {} a buffer holds on {}",
                        desc.label, desc.bytes, limit, m_state->adapter.name));
    }

    std::shared_ptr<const Allocation> allocation =
        m_state->allocator.Allocate(desc.bytes, desc.memory);
    m_state->initializer.Zero(allocation);
    return BufferAccess::Create(Ref<Device>(this), desc, std::move(allocation), 0);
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

    BorrowedMemory borrowed = m_state->allocator.Borrow(memory, std::move(keep));
    const MemoryType type =
        borrowed.storage->host.empty() ? MemoryType::Device : MemoryType::Shared;
    return BufferAccess::Create(Ref<Device>(this),
                                BufferDesc{memory.size(), type, std::move(label)},
                                std::move(borrowed.storage), borrowed.offset);
}

Ref<Buffer> Device::ImportBuffer(const ExportedMemory&, std::string_view) {
    util::ThrowUnimplemented("Device::ImportBuffer");
}

Ref<Texture> Device::CreateTexture(const TextureDesc&) {
    util::ThrowUnimplemented("Device::CreateTexture");
}

Ref<Texture> Device::ImportTexture(const ExportedMemory&, const TextureDesc&) {
    util::ThrowUnimplemented("Device::ImportTexture");
}

Ref<Sampler> Device::CreateSampler(const SamplerDesc&) {
    util::ThrowUnimplemented("Device::CreateSampler");
}

bool Device::Supports(Format, TextureUsage) const {
    return false;
}

Ref<Timeline> Device::CreateTimeline(const TimelineDesc&) {
    util::ThrowUnimplemented("Device::CreateTimeline");
}

Ref<Timeline> Device::ImportTimeline(const ExportedTimeline&) {
    util::ThrowUnimplemented("Device::ImportTimeline");
}

CommandQueue& Device::GetQueue(QueueKind kind) {
    const std::lock_guard<std::mutex> lock(m_state->mutex);
    const std::vector<std::shared_ptr<CommandQueue>>& queues = m_state->queues[kind];
    return queues.empty() ? AddQueue(kind) : *queues.front();
}

CommandQueue& Device::CreateQueue(const QueueDesc& desc) {
    if (desc.priority != QueuePriority::Normal) {
        util::ThrowUnimplemented("queue priorities");
    }
    if (desc.timing) {
        util::ThrowUnimplemented("queue timing");
    }

    const std::lock_guard<std::mutex> lock(m_state->mutex);
    if (m_state->queues[desc.kind].empty()) {
        AddQueue(desc.kind);
    }
    return AddQueue(desc.kind);
}

CommandQueue& Device::AdoptStream(int64_t) {
    util::ThrowUnimplemented("Device::AdoptStream");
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

std::vector<HeapBudget> Device::MemoryBudget() const {
    util::ThrowUnimplemented("Device::MemoryBudget");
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
