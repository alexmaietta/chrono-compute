// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstddef>
#include <cstdint>
#include <map>
#include <memory>
#include <mutex>
#include <string_view>
#include <utility>
#include <vector>

#include "chrono_compute/device/backends/backend.h"
#include "chrono_compute/device/memory/allocation.h"
#include "chrono_compute/device/memory/allocator.h"
#include "chrono_compute/device/programs/entry_point.h"
#include "chrono_compute/util/span.h"

namespace chrono_compute::device {

class KernelCache {
  public:
    KernelCache(backends::BackendDevice& backend, const backends::BackendProvider& provider,
                Determinism determinism);

    const backends::BackendKernel& Load(const EntryPointInfo& entry);

  private:
    const EmbeddedCode& SelectCode(const EntryPointInfo& entry) const;

    backends::BackendDevice& m_backend;
    const backends::BackendProvider& m_provider;
    Determinism m_determinism;
    std::mutex m_mutex;
    std::map<std::pair<const KernelModule*, std::string_view>,
             std::shared_ptr<const backends::BackendKernel>>
        m_kernels;
};

struct PointerUse {
    uint32_t paramOffset = 0;
    std::shared_ptr<const Allocation> allocation;
    uint64_t start = 0;
};

void RequireParamBytes(const EntryPointInfo& entry, util::Span<const std::byte> params);

std::vector<std::byte> EncodeAddress(uint64_t address);

std::vector<PointerUse> FindPointerUses(const EntryPointInfo& entry,
                                        util::Span<const std::byte> params,
                                        const Allocator& allocator);

} // namespace chrono_compute::device
