// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/util/retirement.h"

#include <algorithm>
#include <limits>
#include <string_view>
#include <utility>

#include <fmt/format.h>

#include "chrono_compute/util/error.h"
#include "chrono_compute/util/log.h"

namespace chrono_compute::util {
namespace {

constexpr std::string_view kReleaseTask = "a retired resource's release";

}

void Retirement::Retire(Release release) {
    if (!release) {
        return;
    }

    {
        const std::lock_guard<std::mutex> lock(m_mutex);
        PruneFinished();
        if (OldestInUse() <= m_generation) {
            m_deferred.push_back({m_generation, std::move(release)});
            return;
        }
    }
    RunLoggingExceptions(kReleaseTask, release);
}

uint64_t Retirement::Pin() {
    const std::lock_guard<std::mutex> lock(m_mutex);
    ++m_pinned[m_generation];
    return m_generation;
}

void Retirement::Unpin(uint64_t generation, Finished finished) {
    const std::lock_guard<std::mutex> lock(m_mutex);
    const auto found = m_pinned.find(generation);
    if (found == m_pinned.end()) {
        throw Error(fmt::format("Unpinning generation {}, which nothing pins", generation));
    }

    if (--found->second == 0) {
        m_pinned.erase(found);
    }
    if (finished && !finished()) {
        m_finishing.push_back({generation, std::move(finished)});
    }
}

void Retirement::SetGeneration(uint64_t generation) {
    const std::lock_guard<std::mutex> lock(m_mutex);
    if (generation < m_generation) {
        throw Error(fmt::format("Moving the retirement generation back from {} to {}", m_generation,
                                generation));
    }
    m_generation = generation;
}

void Retirement::Drain() {
    std::vector<Release> due;
    {
        const std::lock_guard<std::mutex> lock(m_mutex);
        PruneFinished();
        const uint64_t oldest = OldestInUse();
        while (!m_deferred.empty() && m_deferred.front().generation < oldest) {
            due.push_back(std::move(m_deferred.front().release));
            m_deferred.pop_front();
        }
    }

    for (const Release& release : due) {
        RunLoggingExceptions(kReleaseTask, release);
    }
}

bool Retirement::IsVisible(uint64_t since) const {
    const std::lock_guard<std::mutex> lock(m_mutex);
    if (!m_pinned.empty() && m_pinned.rbegin()->first >= since) {
        return true;
    }
    return std::any_of(m_finishing.begin(), m_finishing.end(), [&](const Finishing& finishing) {
        return finishing.generation >= since && !finishing.finished();
    });
}

uint64_t Retirement::Generation() const {
    const std::lock_guard<std::mutex> lock(m_mutex);
    return m_generation;
}

size_t Retirement::DeferredCount() const {
    const std::lock_guard<std::mutex> lock(m_mutex);
    return m_deferred.size();
}

void Retirement::PruneFinished() {
    const auto finished = [](const Finishing& finishing) { return finishing.finished(); };
    m_finishing.erase(std::remove_if(m_finishing.begin(), m_finishing.end(), finished),
                      m_finishing.end());
}

uint64_t Retirement::OldestInUse() const {
    uint64_t oldest =
        m_pinned.empty() ? std::numeric_limits<uint64_t>::max() : m_pinned.begin()->first;
    for (const Finishing& finishing : m_finishing) {
        oldest = std::min(oldest, finishing.generation);
    }
    return oldest;
}

} // namespace chrono_compute::util
