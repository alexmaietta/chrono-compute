// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "chrono_compute/device/adapter.h"
#include "chrono_compute/device/execution/operation.h"
#include "chrono_compute/device/execution/queue.h"
#include "chrono_compute/device/execution/timeline.h"
#include "chrono_compute/device/interop.h"
#include "chrono_compute/device/memory/buffer.h"
#include "chrono_compute/device/memory/texture.h"
#include "chrono_compute/device/programs/entry_point.h"
#include "chrono_compute/device/ref.h"
#include "chrono_compute/device_export.h"
#include "chrono_compute/util/span.h"

namespace chrono_compute::device {

class CHRONO_COMPUTE_DEVICE_API Adoption {
  public:
    Adoption() = default;
    Adoption(const Adoption&) = default;
    Adoption& operator=(const Adoption&) = default;
    virtual ~Adoption();
};

struct DeviceDesc {
    std::optional<Backend> backend;
    std::string adapter;
    Features required;
    Features withheld;
    Determinism determinism = Determinism::None;
    std::shared_ptr<const Adoption> adoption;
};

enum class QueuePriority : uint32_t { Low, Normal, High };

struct QueueDesc {
    QueueKind kind = QueueKind::Compute;
    QueuePriority priority = QueuePriority::Normal;
    bool timing = false;
};

struct HeapBudget {
    uint64_t usedBytes = 0;
    uint64_t budgetBytes = 0;
    bool deviceLocal = false;
};

CHRONO_COMPUTE_DEVICE_API std::vector<AdapterInfo>
EnumerateAdapters(std::optional<Backend> backend = {});

class CHRONO_COMPUTE_DEVICE_API Device : public RefCounted {
  public:
    static Ref<Device> Create(const DeviceDesc& desc = {});
    static Ref<Device> Get(std::optional<Backend> backend = {}, std::string_view adapter = {});

    ~Device() override;

    const AdapterInfo& Adapter() const;
    bool Has(Feature feature) const;
    Determinism GetDeterminism() const;

    Ref<Buffer> CreateBuffer(const BufferDesc& desc);
    Ref<Buffer> CreateBuffer(util::Span<const std::byte> contents, std::string label = {});
    Ref<Buffer> Borrow(util::Span<std::byte> memory, std::shared_ptr<void> keep = {},
                       std::string label = {});

    Ref<Buffer> ImportBuffer(const ExportedMemory& memory, std::string_view label = {});

    Ref<Texture> CreateTexture(const TextureDesc& desc);
    Ref<Texture> ImportTexture(const ExportedMemory& memory, const TextureDesc& desc);
    Ref<Sampler> CreateSampler(const SamplerDesc& desc);
    bool Supports(Format format, TextureUsage usage) const;

    Ref<Timeline> CreateTimeline(const TimelineDesc& desc = {});
    Ref<Timeline> ImportTimeline(const ExportedTimeline& timeline);

    CommandQueue& GetQueue(QueueKind kind = QueueKind::Compute);
    CommandQueue& CreateQueue(const QueueDesc& desc = {});
    CommandQueue& AdoptStream(int64_t stream);
    void Flush();
    void Synchronize();

    MemoryStats MemoryUsage() const;
    std::vector<HeapBudget> MemoryBudget() const;
    TrafficStats Traffic() const;

  private:
    struct State;

    Device(const AdapterInfo& adapter, const DeviceDesc& desc);

    CommandQueue& AddQueue(QueueKind kind);
    std::vector<CommandQueue*> ListQueues() const;

    std::unique_ptr<State> m_state;
};

} // namespace chrono_compute::device
