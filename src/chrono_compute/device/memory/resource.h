// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <atomic>
#include <memory>

namespace chrono_compute::device {

struct Resource {
    Resource() = default;
    Resource(const Resource&) = delete;
    Resource& operator=(const Resource&) = delete;
    virtual ~Resource();
};

template <class T> bool IsSoleOwner(const std::shared_ptr<T>& held) {
    const bool sole = held.use_count() == 1;
    std::atomic_thread_fence(std::memory_order_acquire);
    return sole;
}

} // namespace chrono_compute::device
