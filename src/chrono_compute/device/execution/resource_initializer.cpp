// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/execution/resource_initializer.h"

#include <algorithm>
#include <cstdint>
#include <cstring>
#include <utility>

namespace chrono_compute::device {

ResourceInitializer::ResourceInitializer(std::unique_ptr<backends::BackendQueue> backend,
                                         const Features& features)
    : m_hostAddressable(features.Has(Feature::HostMemoryAccess)), m_sink(std::move(backend)) {}

void ResourceInitializer::Zero(const std::shared_ptr<const Allocation>& allocation) {
    if (allocation->zeroed || allocation->bytes == 0) {
        return;
    }

    if (!allocation->host.empty()) {
        std::fill(allocation->host.begin(), allocation->host.end(), std::byte{0});
    } else if (m_hostAddressable) {
        std::memset(reinterpret_cast<void*>(uintptr_t(allocation->address)), 0,
                    size_t(allocation->bytes));
    } else {
        const std::lock_guard<std::mutex> lock(m_mutex);
        m_uncleared.push_back(allocation);
    }
}

void ResourceInitializer::Precede(Recording& recording) {
    const std::lock_guard<std::mutex> lock(m_mutex);
    if (!m_uncleared.empty()) {
        SubmitClears();
    }

    const uint64_t cleared = m_sink.Submitted();
    if (m_sink.Completed() < cleared) {
        recording.Follow({m_sink.Timeline(), cleared});
    }
}

void ResourceInitializer::Retire() {
    const std::lock_guard<std::mutex> lock(m_mutex);
    m_sink.Retire(m_sink.Completed());
}

void ResourceInitializer::SubmitClears() {
    Recording clears;
    for (const std::weak_ptr<const Allocation>& uncleared : std::exchange(m_uncleared, {})) {
        std::shared_ptr<const Allocation> allocation = uncleared.lock();
        if (!allocation) {
            continue;
        }

        const Access access{*allocation, 0, allocation->bytes, AccessMode::Write};
        clears.Record(FillCommand{{*allocation, 0}, allocation->bytes, 0}, {&access, 1});
        clears.Retain(allocation);
    }

    if (!clears.Empty()) {
        m_sink.Submit(clears.Finish());
    }
}

} // namespace chrono_compute::device
