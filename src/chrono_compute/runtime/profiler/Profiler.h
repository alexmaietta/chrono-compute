// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <string_view>
#include <vector>

namespace chrono_compute {

struct ProfileFrame;
struct ProfileRecorder;
struct ProfileTimeline;
struct ProfileZone;

class ProfileName {
  public:
    explicit ProfileName(std::string_view text);

    const std::string& GetText() const
    {
        return *m_text;
    }

    bool operator==(const ProfileName& other) const
    {
        return m_text == other.m_text;
    }

    bool operator!=(const ProfileName& other) const
    {
        return m_text != other.m_text;
    }

  private:
    const std::string* m_text;
};

class ProfileDomain {
  public:
    explicit ProfileDomain(std::string_view name);

    static ProfileDomain Main();
    static ProfileDomain Current();
    static void SetCurrent(const ProfileDomain& domain);

    const std::string& GetName() const;

    void BeginFrame() const;
    std::optional<uint64_t> GetCurrentFrame() const;
    std::vector<ProfileFrame> GetFrames() const;
    void AddZone(uint64_t frame, const ProfileZone& zone) const;

    bool operator==(const ProfileDomain& other) const
    {
        return m_timeline == other.m_timeline;
    }

    bool operator!=(const ProfileDomain& other) const
    {
        return m_timeline != other.m_timeline;
    }

  private:
    friend struct ProfileRecorder;

    ProfileTimeline* m_timeline;
};

struct ProfileTrack {
    std::string name;
    bool is_gpu = false;
};

struct ProfileZone {
    ProfileName name;
    uint32_t track = 0;
    uint32_t depth = 0;
    uint64_t start_ns = 0;
    uint64_t end_ns = 0;
};

struct ProfileSample {
    ProfileName name;
    uint32_t track = 0;
    uint64_t time_ns = 0;
    double value = 0;
};

struct ProfileMark {
    ProfileName name;
    uint32_t track = 0;
    uint64_t time_ns = 0;
};

struct ProfileFrame {
    ProfileDomain domain;
    uint64_t index = 0;
    uint64_t start_ns = 0;
    uint64_t end_ns = 0;
    std::vector<ProfileZone> zones;
    std::vector<ProfileSample> samples;
    std::vector<ProfileMark> marks;
};

class ProfileSink {
  public:
    virtual ~ProfileSink();

    virtual void BeginZone(const ProfileName&) {}

    virtual void EndZone(const ProfileName&) {}

    virtual void RecordCounter(const ProfileName&, double) {}

    virtual void RecordMark(const ProfileName&) {}

    virtual void NameThread(const std::string&) {}
};

inline constexpr size_t default_profile_history = 300;

void SetProfiling(bool enabled);
bool IsProfiling();
void SetKernelZones(bool enabled);
bool HasKernelZones();

uint64_t GetProfileTime();
void RecordCounter(const ProfileName& name, double value);
void RecordMark(const ProfileName& name);
void SetThreadName(const std::string& name);

std::vector<ProfileFrame> GetProfileFrames();
void SetProfileHistory(size_t max_frames);
void ClearProfile();

std::vector<ProfileTrack> GetProfileTracks();
uint32_t AddGpuTrack(const std::string& name);

void AddProfileSink(std::shared_ptr<ProfileSink> sink);
void RemoveProfileSink(const std::shared_ptr<ProfileSink>& sink);

}  // namespace chrono_compute
