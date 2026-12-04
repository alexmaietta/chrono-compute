// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstdint>
#include <optional>
#include <string_view>
#include <vector>

#include "chrono_compute/profiler_export.h"

namespace chrono_compute::profiler {

class CHRONO_COMPUTE_PROFILER_API ZoneId {
  public:
    static ZoneId Named(std::string_view name);
    static std::optional<ZoneId> FromIndex(uint32_t index);

    std::string_view Name() const;

    uint32_t Index() const {
        return m_index;
    }

    friend bool operator==(ZoneId a, ZoneId b) {
        return a.m_index == b.m_index;
    }

    friend bool operator!=(ZoneId a, ZoneId b) {
        return a.m_index != b.m_index;
    }

  private:
    explicit ZoneId(uint32_t index) : m_index(index) {}

    uint32_t m_index;
};

class CHRONO_COMPUTE_PROFILER_API Domain {
  public:
    static Domain Main();
    static Domain Named(std::string_view name);
    static Domain Current();
    static std::optional<Domain> FromIndex(uint32_t index);

    std::string_view Name() const;

    uint32_t Index() const {
        return m_index;
    }

    friend bool operator==(Domain a, Domain b) {
        return a.m_index == b.m_index;
    }

    friend bool operator!=(Domain a, Domain b) {
        return a.m_index != b.m_index;
    }

  private:
    explicit Domain(uint32_t index) : m_index(index) {}

    uint32_t m_index;
};

CHRONO_COMPUTE_PROFILER_API std::vector<Domain> GetDomains();

CHRONO_COMPUTE_PROFILER_API void SetThreadDomain(Domain domain);

} // namespace chrono_compute::profiler
