// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <atomic>
#include <string>
#include <string_view>
#include <vector>

#include "chrono_compute/profiler/frame.h"
#include "chrono_compute/profiler/record.h"
#include "chrono_compute/profiler/zone.h"

namespace chrono_compute::profiler::test {

inline Domain CreateDomain(std::string_view name) {
    static std::atomic<int> created{0};
    return Domain::Named(std::string(name) + " " + std::to_string(created++));
}

class Recording {
  public:
    explicit Recording(std::string_view domain) : m_domain(CreateDomain(domain)) {
        SetEnabled(true);
        SetThreadDomain(m_domain);
        BeginFrame(m_domain);
    }

    ~Recording() {
        SetThreadDomain(Domain::Main());
        SetEnabled(false);
    }

    Recording(const Recording&) = delete;
    Recording& operator=(const Recording&) = delete;

    Domain GetDomain() const {
        return m_domain;
    }

    Frame Finish() {
        BeginFrame(m_domain);
        return GetFrames(m_domain).back();
    }

  private:
    Domain m_domain;
};

} // namespace chrono_compute::profiler::test
