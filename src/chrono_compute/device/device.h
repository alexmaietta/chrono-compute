// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstddef>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

#include "chrono_compute/device/adapter.h"
#include "chrono_compute/device/execution/operation.h"
#include "chrono_compute/device/execution/queue.h"
#include "chrono_compute/device/memory/buffer.h"
#include "chrono_compute/device/programs/entry_point.h"
#include "chrono_compute/device/ref.h"
#include "chrono_compute/device_export.h"
#include "chrono_compute/util/span.h"

namespace chrono_compute::device {

struct DeviceDesc {
    std::optional<Backend> backend;
    std::string adapter;
    Features required;
    Features withheld;
    Determinism determinism = Determinism::None;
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

    CommandQueue& GetQueue(QueueKind kind = QueueKind::Compute);
    CommandQueue& CreateQueue(QueueKind kind = QueueKind::Compute);
    void Flush();
    void Synchronize();

    MemoryStats MemoryUsage() const;
    TrafficStats Traffic() const;

  private:
    struct State;

    Device(const AdapterInfo& adapter, const DeviceDesc& desc);

    CommandQueue& AddQueue(QueueKind kind);
    std::vector<CommandQueue*> ListQueues() const;

    std::unique_ptr<State> m_state;
};

} // namespace chrono_compute::device
