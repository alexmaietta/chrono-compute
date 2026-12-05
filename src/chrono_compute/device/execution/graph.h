// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstddef>
#include <memory>
#include <mutex>

#include "chrono_compute/device/execution/operation.h"
#include "chrono_compute/device/programs/entry_point.h"
#include "chrono_compute/device/ref.h"
#include "chrono_compute/device_export.h"
#include "chrono_compute/util/span.h"

namespace chrono_compute::device {

class Device;
struct CapturedGraph;
struct DeviceServices;

class CHRONO_COMPUTE_DEVICE_API Graph : public RefCounted {
  public:
    ~Graph() override;

    Device& GetDevice() const;

    void Update(const EntryPointInfo& entry, util::Span<const std::byte> params, size_t index = 0);

    template <class P>
    void Update(const EntryPoint<P>& entry, const typename EntryPoint<P>::Params& params,
                size_t index = 0) {
        Update(entry, AsParamBytes(params), index);
    }

  private:
    friend class CommandQueue;

    Graph(Ref<Device> device, QueueKind kind, const DeviceServices& services,
          std::shared_ptr<CapturedGraph> captured);

    std::shared_ptr<const CapturedGraph> Share() const;

    Ref<Device> m_device;
    QueueKind m_kind;
    const DeviceServices& m_services;
    mutable std::mutex m_mutex;
    std::shared_ptr<CapturedGraph> m_captured;
};

} // namespace chrono_compute::device
