// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/cpu/CpuTimestamp.h"

#include <chrono>

#include "chrono_compute/runtime/core/Error.h"

namespace chrono_compute {

uint64_t CpuTimestamp::ReadNanoseconds() const
{
    if (!m_nanoseconds)
        throw ArgumentError("Reading a timestamp needs submitted work that writes it");
    return *m_nanoseconds;
}

void CpuTimestamp::Record()
{
    const auto now = std::chrono::steady_clock::now().time_since_epoch();
    m_nanoseconds =
        static_cast<uint64_t>(std::chrono::duration_cast<std::chrono::nanoseconds>(now).count());
}

}  // namespace chrono_compute
