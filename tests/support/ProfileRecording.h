// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <atomic>
#include <string>

#include "chrono_compute/runtime/profiler/Profiler.h"

namespace chrono_compute {

inline ProfileDomain CreateProfileDomain()
{
    static std::atomic<int> domain_count{0};
    return ProfileDomain("test domain " + std::to_string(domain_count++));
}

class ProfileRecording {
  public:
    ProfileRecording()
        : m_domain(CreateProfileDomain())
    {
        SetProfiling(true);
        ProfileDomain::SetCurrent(m_domain);
        m_domain.BeginFrame();
    }

    ~ProfileRecording()
    {
        ProfileDomain::SetCurrent(ProfileDomain::Main());
        SetProfiling(false);
    }

    ProfileRecording(const ProfileRecording&) = delete;
    ProfileRecording& operator=(const ProfileRecording&) = delete;

    const ProfileDomain& GetDomain() const
    {
        return m_domain;
    }

    ProfileFrame Finish() const
    {
        m_domain.BeginFrame();
        return m_domain.GetFrames().back();
    }

  private:
    const ProfileDomain m_domain;
};

}  // namespace chrono_compute
