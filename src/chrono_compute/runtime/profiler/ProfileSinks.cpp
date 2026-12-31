// SPDX-License-Identifier: BSD-3-Clause

#include <algorithm>
#include <exception>
#include <mutex>
#include <string>
#include <utility>

#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/core/Logger.h"
#include "chrono_compute/runtime/profiler/Profiler.h"
#include "chrono_compute/runtime/profiler/ProfilerState.h"

namespace chrono_compute {

namespace {

struct SinkList {
    static SinkList& Get()
    {
        static SinkList& list = *new SinkList();
        return list;
    }

    void Replace(ProfileSinks changed)
    {
        ProfileSwitches::Get().sinks = !changed.empty();
        current = std::make_shared<const ProfileSinks>(std::move(changed));
    }

    std::mutex mutex;
    std::shared_ptr<const ProfileSinks> current = std::make_shared<const ProfileSinks>();
};

thread_local bool t_is_in_sink = false;

void RemoveFailedSink(const std::shared_ptr<ProfileSink>& sink, const std::string& reason)
{
    RemoveProfileSink(sink);
    LogError("A profile sink failed and was removed, {}", reason);
}

}  // namespace

ProfileSink::~ProfileSink() = default;

void AddProfileSink(std::shared_ptr<ProfileSink> sink)
{
    if (!sink)
        throw ArgumentError("AddProfileSink needs a sink, got an empty pointer");

    SinkList& list = SinkList::Get();
    const std::lock_guard<std::mutex> lock(list.mutex);
    ProfileSinks changed = *list.current;
    changed.push_back(std::move(sink));
    list.Replace(std::move(changed));
}

void RemoveProfileSink(const std::shared_ptr<ProfileSink>& sink)
{
    SinkList& list = SinkList::Get();
    const std::lock_guard<std::mutex> lock(list.mutex);
    ProfileSinks changed = *list.current;
    changed.erase(std::remove(changed.begin(), changed.end(), sink), changed.end());
    list.Replace(std::move(changed));
}

std::shared_ptr<const ProfileSinks> GetSinks()
{
    if (!ProfileSwitches::Get().sinks || t_is_in_sink)
        return nullptr;

    SinkList& list = SinkList::Get();
    const std::lock_guard<std::mutex> lock(list.mutex);
    return list.current;
}

void CallSinks(
    const std::shared_ptr<const ProfileSinks>& sinks,
    const std::function<void(ProfileSink&)>& call
) noexcept
{
    if (!sinks)
        return;

    t_is_in_sink = true;
    for (const std::shared_ptr<ProfileSink>& sink : *sinks)
    {
        try
        {
            call(*sink);
        }
        catch (const std::exception& error)
        {
            RemoveFailedSink(sink, error.what());
        }
        catch (...)
        {
            RemoveFailedSink(sink, "it threw an unknown exception");
        }
    }
    t_is_in_sink = false;
}

}  // namespace chrono_compute
