// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/profiler/Roctx.h"

#include <memory>
#include <mutex>
#include <string>

#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/core/Format.h"
#include "chrono_compute/runtime/core/Library.h"
#include "chrono_compute/runtime/core/LibrarySearch.h"
#include "chrono_compute/runtime/core/Logger.h"
#include "chrono_compute/runtime/profiler/Profiler.h"

namespace chrono_compute {

namespace {

LibrarySearch SearchRoctx()
{
    LibrarySearch search("rocprofiler-sdk-roctx");
    search.AddLoaded();
    return search;
}

class RoctxSink : public ProfileSink {
  public:
    RoctxSink();

    void BeginZone(const ProfileName& name) override;
    void EndZone(const ProfileName& name) override;
    void RecordCounter(const ProfileName& name, double value) override;
    void RecordMark(const ProfileName& name) override;
    void NameThread(const std::string& name) override;

  private:
    const Library m_library;
    int (*const m_push_range)(const char*);
    int (*const m_pop_range)();
    void (*const m_mark)(const char*);
    int (*const m_name_thread)(const char*);
};

RoctxSink::RoctxSink()
    : m_library(SearchRoctx().Open()),
      m_push_range(m_library.GetFunction<int(const char*)>("roctxRangePushA")),
      m_pop_range(m_library.GetFunction<int()>("roctxRangePop")),
      m_mark(m_library.GetFunction<void(const char*)>("roctxMarkA")),
      m_name_thread(m_library.GetFunction<int(const char*)>("roctxNameOsThread"))
{
}

void RoctxSink::BeginZone(const ProfileName& name)
{
    m_push_range(name.GetText().c_str());
}

void RoctxSink::EndZone(const ProfileName&)
{
    m_pop_range();
}

void RoctxSink::RecordCounter(const ProfileName& name, double value)
{
    m_mark(FormatText("{} {}", name.GetText(), value).c_str());
}

void RoctxSink::RecordMark(const ProfileName& name)
{
    m_mark(name.GetText().c_str());
}

void RoctxSink::NameThread(const std::string& name)
{
    m_name_thread(name.c_str());
}

}  // namespace

bool AttachRoctx()
{
    static std::mutex mutex;
    static bool is_attached = false;
    const std::lock_guard<std::mutex> lock(mutex);
    if (is_attached)
        return true;

    try
    {
        AddProfileSink(std::make_shared<RoctxSink>());
        is_attached = true;
    }
    catch (const DriverError& error)
    {
        LogDebug("rocTX is not available, {}", error.what());
    }
    return is_attached;
}

}  // namespace chrono_compute
