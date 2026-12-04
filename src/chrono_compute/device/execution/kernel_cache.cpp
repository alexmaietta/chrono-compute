// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/execution/kernel_cache.h"

#include <fmt/format.h>

#include "chrono_compute/util/error.h"

namespace chrono_compute::device {

KernelCache::KernelCache(backends::BackendDevice& backend, const backends::BackendEntry& entry,
                         Determinism determinism)
    : m_backend(backend), m_backendKind(entry.backend), m_target(entry.kernelTarget),
      m_determinism(determinism) {}

std::shared_ptr<const backends::BackendKernel> KernelCache::Load(const EntryPointInfo& entry) {
    const std::lock_guard<std::mutex> lock(m_mutex);
    std::shared_ptr<const backends::BackendKernel>& kernel =
        m_kernels[{&entry.Module(), entry.Name()}];
    if (!kernel) {
        kernel = m_backend.LoadKernel(SelectCode(entry), entry);
    }
    return kernel;
}

const EmbeddedCode& KernelCache::SelectCode(const EntryPointInfo& entry) const {
    const EmbeddedCode* selected = nullptr;
    for (const EmbeddedCode& code : entry.Module().code) {
        const bool runs = code.target == m_target && code.determinism >= m_determinism &&
                          (code.entry.empty() || code.entry == entry.Name());
        if (runs && (!selected || code.determinism < selected->determinism)) {
            selected = &code;
        }
    }

    if (!selected) {
        throw util::UnsupportedError(
            fmt::format("kernel {} of module {} has no {} code as deterministic as the device "
                        "requires",
                        entry.Name(), entry.Module().name, BackendName(m_backendKind)));
    }
    return *selected;
}

} // namespace chrono_compute::device
