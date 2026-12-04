// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstddef>
#include <cstdint>
#include <deque>
#include <functional>
#include <map>
#include <mutex>
#include <vector>

#include "chrono_compute/util_export.h"

namespace chrono_compute::util {

class CHRONO_COMPUTE_UTIL_API Retirement {
  public:
    using Release = std::function<void()>;
    using Finished = std::function<bool()>;

    void Retire(Release release);

    uint64_t Pin();
    void Unpin(uint64_t generation, Finished finished = {});

    void SetGeneration(uint64_t generation);

    void Drain();

    bool IsVisible(uint64_t since) const;

    uint64_t Generation() const;

    size_t DeferredCount() const;

  private:
    struct Deferred {
        uint64_t generation = 0;
        Release release;
    };

    struct Finishing {
        uint64_t generation = 0;
        Finished finished;
    };

    void PruneFinished();
    uint64_t OldestInUse() const;

    mutable std::mutex m_mutex;
    uint64_t m_generation = 0;
    std::map<uint64_t, uint32_t> m_pinned;
    std::vector<Finishing> m_finishing;
    std::deque<Deferred> m_deferred;
};

} // namespace chrono_compute::util
