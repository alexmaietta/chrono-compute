// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/execution/kernels.h"

#include <cstring>
#include <utility>

#include <fmt/format.h>

#include "chrono_compute/util/error.h"

namespace chrono_compute::device {

KernelCache::KernelCache(backends::BackendDevice& backend,
                         const backends::BackendProvider& provider, Determinism determinism)
    : m_backend(backend), m_provider(provider), m_determinism(determinism) {}

const backends::BackendKernel& KernelCache::Load(const EntryPointInfo& entry) {
    const std::lock_guard<std::mutex> lock(m_mutex);
    std::shared_ptr<const backends::BackendKernel>& kernel =
        m_kernels[{&entry.Module(), entry.Name()}];
    if (!kernel) {
        kernel = m_backend.LoadKernel(SelectCode(entry), entry);
    }
    return *kernel;
}

const EmbeddedCode& KernelCache::SelectCode(const EntryPointInfo& entry) const {
    const EmbeddedCode* selected = nullptr;
    for (const EmbeddedCode& code : entry.Module().code) {
        const bool runs = code.target == m_provider.Target() && code.determinism >= m_determinism &&
                          code.entry == entry.Name();
        if (runs && (!selected || code.determinism < selected->determinism)) {
            selected = &code;
        }
    }

    if (!selected) {
        throw util::UnsupportedError(
            fmt::format("kernel {} of module {} has no {} code as deterministic as the device "
                        "requires",
                        entry.Name(), entry.Module().name, BackendName(m_provider.Kind())));
    }
    return *selected;
}

std::vector<std::byte> EncodeAddress(uint64_t address) {
    std::vector<std::byte> bytes(sizeof(address));
    std::memcpy(bytes.data(), &address, sizeof(address));
    return bytes;
}

void RequireParamBytes(const EntryPointInfo& entry, util::Span<const std::byte> params) {
    if (params.size() != entry.ParamBytes()) {
        throw util::Error(fmt::format("kernel {} takes {} bytes of params, not {}", entry.Name(),
                                      entry.ParamBytes(), params.size()));
    }
}

std::vector<PointerUse> FindPointerUses(const EntryPointInfo& entry,
                                        util::Span<const std::byte> params,
                                        const Allocator& allocator) {
    std::vector<PointerUse> uses;
    for (const uint32_t offset : entry.PointerOffsets()) {
        uint64_t address = 0;
        std::memcpy(&address, params.data() + offset, sizeof(address));
        if (address == 0) {
            continue;
        }

        std::shared_ptr<const Allocation> allocation = allocator.Find(address);
        if (!allocation) {
            throw util::Error(fmt::format("kernel {} has a pointer at params byte {} to {:#x}, "
                                          "which no buffer of its device holds",
                                          entry.Name(), offset, address));
        }
        const uint64_t start = address - allocation->address;
        uses.push_back({offset, std::move(allocation), start});
    }
    return uses;
}

} // namespace chrono_compute::device
