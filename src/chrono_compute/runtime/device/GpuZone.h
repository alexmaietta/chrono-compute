// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <memory>

#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/profiler/ProfileZones.h"

namespace chrono_compute {

struct GpuZone;

class ScopedGpuZone {
  public:
    ScopedGpuZone(const ProfileName& name, const Stream& stream);
    ~ScopedGpuZone();

    ScopedGpuZone(const ScopedGpuZone&) = delete;
    ScopedGpuZone& operator=(const ScopedGpuZone&) = delete;

  private:
    const ScopedZone m_cpu_zone;
    const Stream m_stream;
    std::unique_ptr<GpuZone> m_gpu_zone;
};

}  // namespace chrono_compute

#ifdef CHRONO_COMPUTE_PROFILE_DISABLED

#define CHRONO_COMPUTE_PROFILE_GPU_ZONE(name, stream)                                              \
    static_cast<void>(sizeof("" name) + sizeof((stream)))

#else

#define CHRONO_COMPUTE_PROFILE_GPU_ZONE(name, stream)                                              \
    CHRONO_COMPUTE_PROFILE_NAME(CHRONO_COMPUTE_PROFILE_JOIN(cc_zone_name_, __LINE__), name);       \
    const ::chrono_compute::ScopedGpuZone CHRONO_COMPUTE_PROFILE_JOIN(cc_zone_, __LINE__)(         \
        CHRONO_COMPUTE_PROFILE_JOIN(cc_zone_name_, __LINE__), stream                               \
    )

#endif
