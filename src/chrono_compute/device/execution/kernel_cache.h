// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <map>
#include <memory>
#include <mutex>
#include <string_view>
#include <utility>

#include "chrono_compute/device/backends/backend.h"
#include "chrono_compute/device/backends/registry.h"
#include "chrono_compute/device/programs/entry_point.h"

namespace chrono_compute::device {

class KernelCache {
  public:
    KernelCache(backends::BackendDevice& backend, const backends::BackendEntry& entry,
                Determinism determinism);

    std::shared_ptr<const backends::BackendKernel> Load(const EntryPointInfo& entry);

  private:
    const EmbeddedCode& SelectCode(const EntryPointInfo& entry) const;

    backends::BackendDevice& m_backend;
    Backend m_backendKind;
    KernelTarget m_target;
    Determinism m_determinism;
    std::mutex m_mutex;
    std::map<std::pair<const KernelModule*, std::string_view>,
             std::shared_ptr<const backends::BackendKernel>>
        m_kernels;
};

} // namespace chrono_compute::device
