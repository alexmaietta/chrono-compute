// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/profiler/Profiler.h"

#include <algorithm>
#include <atomic>
#include <chrono>
#include <deque>
#include <functional>
#include <limits>
#include <mutex>
#include <set>
#include <utility>

#include "chrono_compute/runtime/profiler/ProfilerState.h"

namespace chrono_compute {

struct ProfileTimeline {
    static constexpr uint64_t no_frame = std::numeric_limits<uint64_t>::max();

    explicit ProfileTimeline(std::string_view timeline_name)
        : name(timeline_name)
    {
    }

    ProfileFrame* FindFrame(uint64_t index)
    {
        if (current && current->index == index)
            return &*current;
        if (history.empty())
            return nullptr;

        const uint64_t oldest = history.front().index;
        const uint64_t newest = history.back().index;
        if (index < oldest || index > newest)
            return nullptr;
        return &history[index - oldest];
    }

    const std::string name;
    std::atomic<uint64_t> current_index{no_frame};
    uint64_t frame_count = 0;
    std::optional<ProfileFrame> current;
    std::deque<ProfileFrame> history;
};

namespace {

struct Record {
    ProfileTimeline& timeline;
    uint64_t frame;
    ProfileEvent event;
};

class ThreadBuffer {
  public:
    ThreadBuffer();
    ~ThreadBuffer();

    ThreadBuffer(const ThreadBuffer&) = delete;
    ThreadBuffer& operator=(const ThreadBuffer&) = delete;

    void Add(const Record& record);
    void MoveToFrames();

  private:
    std::mutex m_mutex;
    std::vector<Record> m_records;
};

struct Collectors {
    static Collectors& Get()
    {
        static Collectors& collectors = *new Collectors();
        return collectors;
    }

    std::mutex mutex;
    std::vector<ProfileCollector> functions;
};

thread_local bool t_is_buffer_closed = false;

}  // namespace

struct ProfileRecorder {
    static ProfileRecorder& Get()
    {
        static ProfileRecorder& recorder = *new ProfileRecorder();
        return recorder;
    }

    static ProfileTimeline& GetTimeline(const ProfileDomain& domain)
    {
        return *domain.m_timeline;
    }

    void EmptyBuffers()
    {
        for (ThreadBuffer* buffer : buffers)
            buffer->MoveToFrames();
    }

    void DropOldFrames(ProfileTimeline& timeline) const
    {
        while (timeline.history.size() > max_frames)
            timeline.history.pop_front();
    }

    std::mutex mutex;
    std::deque<ProfileTimeline> timelines;
    std::deque<TrackState> tracks;
    std::vector<ThreadBuffer*> buffers;
    size_t max_frames = default_profile_history;
};

namespace {

const std::string& InternName(std::string_view text)
{
    static std::mutex& mutex = *new std::mutex();
    static std::set<std::string, std::less<>>& names = *new std::set<std::string, std::less<>>();

    const std::lock_guard<std::mutex> lock(mutex);
    const auto found = names.find(text);
    if (found != names.end())
        return *found;

    return *names.emplace(text).first;
}

ProfileTimeline& ResolveTimeline(std::string_view name)
{
    ProfileRecorder& recorder = ProfileRecorder::Get();
    std::deque<ProfileTimeline>& timelines = recorder.timelines;

    const std::lock_guard<std::mutex> lock(recorder.mutex);
    const auto has_name = [name](const ProfileTimeline& timeline) { return timeline.name == name; };
    const auto found = std::find_if(timelines.begin(), timelines.end(), has_name);
    if (found != timelines.end())
        return *found;
    return timelines.emplace_back(name);
}

ProfileDomain& GetThreadDomain()
{
    thread_local ProfileDomain domain = ProfileDomain::Main();
    return domain;
}

void RunCollectors()
{
    Collectors& collectors = Collectors::Get();
    std::vector<ProfileCollector> functions;
    {
        const std::lock_guard<std::mutex> lock(collectors.mutex);
        functions = collectors.functions;
    }

    for (const ProfileCollector collect : functions)
        collect();
}

void AddEvent(ProfileFrame& frame, const ProfileZone& zone)
{
    frame.zones.push_back(zone);
}

void AddEvent(ProfileFrame& frame, const ProfileSample& sample)
{
    frame.samples.push_back(sample);
}

void AddEvent(ProfileFrame& frame, const ProfileMark& mark)
{
    frame.marks.push_back(mark);
}

ThreadBuffer::ThreadBuffer()
{
    ProfileRecorder& recorder = ProfileRecorder::Get();
    const std::lock_guard<std::mutex> lock(recorder.mutex);
    recorder.buffers.push_back(this);
}

ThreadBuffer::~ThreadBuffer()
{
    t_is_buffer_closed = true;

    ProfileRecorder& recorder = ProfileRecorder::Get();
    std::vector<ThreadBuffer*>& buffers = recorder.buffers;
    const std::lock_guard<std::mutex> lock(recorder.mutex);
    MoveToFrames();
    buffers.erase(std::find(buffers.begin(), buffers.end(), this));
}

void ThreadBuffer::Add(const Record& record)
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    m_records.push_back(record);
}

void ThreadBuffer::MoveToFrames()
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    for (const Record& record : m_records)
    {
        ProfileFrame* frame = record.timeline.FindFrame(record.frame);
        if (frame)
            std::visit([frame](const auto& event) { AddEvent(*frame, event); }, record.event);
    }
    m_records.clear();
}

}  // namespace

ProfileName::ProfileName(std::string_view text)
    : m_text(&InternName(text))
{
}

ProfileDomain::ProfileDomain(std::string_view name)
    : m_timeline(&ResolveTimeline(name))
{
}

ProfileDomain ProfileDomain::Main()
{
    static const ProfileDomain main_domain("main");
    return main_domain;
}

ProfileDomain ProfileDomain::Current()
{
    return GetThreadDomain();
}

void ProfileDomain::SetCurrent(const ProfileDomain& domain)
{
    GetThreadDomain() = domain;
}

const std::string& ProfileDomain::GetName() const
{
    return m_timeline->name;
}

void ProfileDomain::BeginFrame() const
{
    if (!IsProfiling() && !GetCurrentFrame())
        return;

    RunCollectors();
    ProfileRecorder& recorder = ProfileRecorder::Get();
    const std::lock_guard<std::mutex> lock(recorder.mutex);
    recorder.EmptyBuffers();

    ProfileTimeline& timeline = *m_timeline;
    const uint64_t now_ns = GetProfileTime();
    if (timeline.current)
    {
        timeline.current->end_ns = now_ns;
        timeline.history.push_back(std::move(*timeline.current));
        timeline.current.reset();
        recorder.DropOldFrames(timeline);
    }

    if (IsProfiling())
    {
        timeline.current = ProfileFrame{*this, timeline.frame_count++, now_ns, 0, {}, {}, {}};
    }
    timeline.current_index = timeline.current ? timeline.current->index : ProfileTimeline::no_frame;
}

std::optional<uint64_t> ProfileDomain::GetCurrentFrame() const
{
    const uint64_t index = m_timeline->current_index;
    if (index == ProfileTimeline::no_frame)
        return std::nullopt;
    return index;
}

std::vector<ProfileFrame> ProfileDomain::GetFrames() const
{
    RunCollectors();
    ProfileRecorder& recorder = ProfileRecorder::Get();
    const std::lock_guard<std::mutex> lock(recorder.mutex);
    recorder.EmptyBuffers();

    const std::deque<ProfileFrame>& history = m_timeline->history;
    return {history.begin(), history.end()};
}

void ProfileDomain::AddZone(uint64_t frame, const ProfileZone& zone) const
{
    const std::lock_guard<std::mutex> lock(ProfileRecorder::Get().mutex);
    ProfileFrame* target = m_timeline->FindFrame(frame);
    if (target)
        AddEvent(*target, zone);
}

void SetProfiling(bool enabled)
{
    ProfileSwitches::Get().profiling = enabled;
}

bool IsProfiling()
{
    return ProfileSwitches::Get().profiling;
}

void SetKernelZones(bool enabled)
{
    ProfileSwitches::Get().kernel_zones = enabled;
}

bool HasKernelZones()
{
    return ProfileSwitches::Get().kernel_zones;
}

uint64_t GetProfileTime()
{
    const auto since_epoch = std::chrono::steady_clock::now().time_since_epoch();
    const auto ns = std::chrono::duration_cast<std::chrono::nanoseconds>(since_epoch);
    return static_cast<uint64_t>(ns.count());
}

void RecordCounter(const ProfileName& name, double value)
{
    CallSinks(GetSinks(), [&](ProfileSink& sink) { sink.RecordCounter(name, value); });
    if (!IsProfiling())
        return;

    ProfileSample sample{name};
    sample.track = GetThreadTrack().index;
    sample.time_ns = GetProfileTime();
    sample.value = value;
    RecordEvent(ProfileDomain::Current(), sample);
}

void RecordMark(const ProfileName& name)
{
    CallSinks(GetSinks(), [&](ProfileSink& sink) { sink.RecordMark(name); });
    if (!IsProfiling())
        return;

    ProfileMark mark{name};
    mark.track = GetThreadTrack().index;
    mark.time_ns = GetProfileTime();
    RecordEvent(ProfileDomain::Current(), mark);
}

void SetThreadName(const std::string& name)
{
    TrackState& track = GetThreadTrack();
    {
        const std::lock_guard<std::mutex> lock(ProfileRecorder::Get().mutex);
        track.description.name = name;
    }
    CallSinks(GetSinks(), [&](ProfileSink& sink) { sink.NameThread(name); });
}

std::vector<ProfileFrame> GetProfileFrames()
{
    RunCollectors();
    ProfileRecorder& recorder = ProfileRecorder::Get();
    std::vector<ProfileFrame> frames;
    {
        const std::lock_guard<std::mutex> lock(recorder.mutex);
        recorder.EmptyBuffers();
        for (const ProfileTimeline& timeline : recorder.timelines)
            frames.insert(frames.end(), timeline.history.begin(), timeline.history.end());
    }

    const auto starts_earlier = [](const ProfileFrame& a, const ProfileFrame& b) {
        return a.start_ns < b.start_ns;
    };
    std::stable_sort(frames.begin(), frames.end(), starts_earlier);
    return frames;
}

void SetProfileHistory(size_t max_frames)
{
    ProfileRecorder& recorder = ProfileRecorder::Get();
    const std::lock_guard<std::mutex> lock(recorder.mutex);
    recorder.max_frames = std::max<size_t>(max_frames, 1);
    for (ProfileTimeline& timeline : recorder.timelines)
        recorder.DropOldFrames(timeline);
}

void ClearProfile()
{
    RunCollectors();
    ProfileRecorder& recorder = ProfileRecorder::Get();
    const std::lock_guard<std::mutex> lock(recorder.mutex);
    recorder.EmptyBuffers();

    for (ProfileTimeline& timeline : recorder.timelines)
    {
        timeline.history.clear();
        if (!timeline.current)
            continue;

        timeline.current->zones.clear();
        timeline.current->samples.clear();
        timeline.current->marks.clear();
    }
}

std::vector<ProfileTrack> GetProfileTracks()
{
    ProfileRecorder& recorder = ProfileRecorder::Get();
    const std::lock_guard<std::mutex> lock(recorder.mutex);

    std::vector<ProfileTrack> tracks;
    tracks.reserve(recorder.tracks.size());
    for (const TrackState& track : recorder.tracks)
        tracks.push_back(track.description);
    return tracks;
}

uint32_t AddGpuTrack(const std::string& name)
{
    return AddTrack({name, true}).index;
}

TrackState& AddTrack(const ProfileTrack& track)
{
    ProfileRecorder& recorder = ProfileRecorder::Get();
    const std::lock_guard<std::mutex> lock(recorder.mutex);
    const uint32_t index = static_cast<uint32_t>(recorder.tracks.size());
    return recorder.tracks.emplace_back(index, track);
}

TrackState& GetThreadTrack()
{
    static std::atomic<int> thread_count{0};
    thread_local TrackState& track = AddTrack({"Thread " + std::to_string(thread_count++), false});
    return track;
}

void RecordEvent(const ProfileDomain& domain, const ProfileEvent& event)
{
    const std::optional<uint64_t> frame = domain.GetCurrentFrame();
    if (!frame || t_is_buffer_closed)
        return;

    thread_local ThreadBuffer buffer;
    buffer.Add({ProfileRecorder::GetTimeline(domain), *frame, event});
}

void AddProfileCollector(ProfileCollector collector)
{
    Collectors& collectors = Collectors::Get();
    const std::lock_guard<std::mutex> lock(collectors.mutex);
    collectors.functions.push_back(collector);
}

}  // namespace chrono_compute
