// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <algorithm>
#include <atomic>
#include <condition_variable>
#include <cstdint>
#include <exception>
#include <mutex>
#include <vector>

#include "chrono_compute/util/thread_pool.h"

namespace chrono_compute::device::backends::cpu {

template <class Body> void ParallelFor(uint32_t count, const Body& body) {
    struct Join {
        std::atomic<uint32_t> next{0};
        std::mutex mutex;
        std::condition_variable finished;
        uint32_t running = 0;
        std::exception_ptr failure;
    } join;

    const auto drain = [&join, &body, count] {
        try {
            for (uint32_t index = join.next++; index < count; index = join.next++) {
                body(index);
            }
        } catch (...) {
            join.next = count;
            const std::lock_guard<std::mutex> lock(join.mutex);
            if (!join.failure) {
                join.failure = std::current_exception();
            }
        }
    };
    const auto finish = [&join] {
        const std::lock_guard<std::mutex> lock(join.mutex);
        if (--join.running == 0) {
            join.finished.notify_one();
        }
    };

    util::ThreadPool& pool = util::ThreadPool::Shared();
    const uint32_t helpers = std::min<uint32_t>(pool.Size(), count > 0 ? count - 1 : 0);
    join.running = helpers;
    std::vector<util::JobId> jobs;
    jobs.reserve(helpers);
    for (uint32_t helper = 0; helper < helpers; ++helper) {
        jobs.push_back(pool.Add([&drain, &finish] {
            drain();
            finish();
        }));
    }

    drain();
    for (const util::JobId job : jobs) {
        if (pool.Take(job)) {
            finish();
        }
    }

    std::unique_lock<std::mutex> lock(join.mutex);
    join.finished.wait(lock, [&join] { return join.running == 0; });
    if (join.failure) {
        std::rethrow_exception(join.failure);
    }
}

} // namespace chrono_compute::device::backends::cpu
