// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/device/KernelLoader.h"

#include <algorithm>
#include <exception>
#include <utility>

#include "chrono_compute/runtime/device/KernelReports.h"

namespace chrono_compute {

namespace {

double ToSeconds(std::chrono::nanoseconds time)
{
    return std::chrono::duration<double>(time).count();
}

LoadedKernel MakeReady(const IKernel* kernel)
{
    std::promise<const IKernel*> ready;
    ready.set_value(kernel);
    return ready.get_future().share();
}

}  // namespace

KernelLoader::PendingLoad::PendingLoad(const HeldKernelCode& held_code)
    : code(held_code),
      result(promise.get_future().share())
{
}

KernelLoader::KernelLoader(
    std::string device_alias,
    IDevice& device,
    KernelReports& reports,
    const KernelLoaderOptions& options
)
    : m_alias(std::move(device_alias)),
      m_device(device),
      m_reports(reports),
      m_options(options)
{
}

KernelLoader::~KernelLoader()
{
    {
        const std::lock_guard<std::mutex> lock(m_mutex);
        m_is_stopping = true;
    }
    m_wake.notify_all();

    for (std::thread& worker : m_workers)
        worker.join();
}

const IKernel& KernelLoader::Load(const KernelCode& code)
{
    {
        const std::lock_guard<std::mutex> lock(m_mutex);
        if (const IKernel* const loaded = FindLoaded(code.hash))
            return *loaded;
    }

    const LoadedKernel requested = Request(code);
    try
    {
        return Wait(requested);
    }
    catch (...)
    {
        requested.wait();
        throw;
    }
}

LoadedKernel KernelLoader::Preload(const HeldKernelCode& code)
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    if (const IKernel* const loaded = FindLoaded(code.code.hash))
        return MakeReady(loaded);
    return FindOrQueue(code)->result;
}

LoadedKernel KernelLoader::Preload(const DeferredKernelCode& code)
{
    const auto pending = std::make_shared<PendingCode>(PendingCode{code, {}, {}});
    pending->timing.next_report = m_options.first_report_delay;
    LoadedKernel result = pending->promise.get_future().share();

    const std::lock_guard<std::mutex> lock(m_mutex);
    m_codes.push_back(pending);
    AddPreloadWorker();
    m_wake.notify_all();
    return result;
}

const IKernel& KernelLoader::Wait(const LoadedKernel& kernel)
{
    constexpr std::chrono::nanoseconds longest_interval = std::chrono::seconds(1);
    const std::chrono::nanoseconds interval =
        std::min(m_options.first_report_delay, longest_interval);
    while (kernel.wait_for(interval) != std::future_status::ready)
        ReportSlowLoads();

    DeliverMessages();
    return *kernel.get();
}

KernelProgress KernelLoader::GetProgress()
{
    DeliverMessages();

    const std::lock_guard<std::mutex> lock(m_mutex);
    KernelProgress progress = {
        {},
        static_cast<int32_t>(m_urgent.size() + m_preloads.size() + m_codes.size()),
        static_cast<int32_t>(m_loaded.size())
    };
    const Clock::time_point now = Clock::now();
    for (const auto& [hash, load] : m_pending)
    {
        if (load->timing.start)
            progress.loading.push_back(
                {load->code.code.name, KernelStage::Compiling, ToSeconds(now - *load->timing.start)}
            );
    }
    if (m_generating)
        progress.loading.push_back(
            {m_generating->code.name,
             KernelStage::Generating,
             ToSeconds(now - *m_generating->timing.start)}
        );

    std::sort(
        progress.loading.begin(),
        progress.loading.end(),
        [](const LoadingKernel& left, const LoadingKernel& right) {
            return left.elapsed_seconds > right.elapsed_seconds;
        }
    );
    return progress;
}

const IKernel* KernelLoader::FindLoaded(uint64_t hash) const
{
    const auto found = m_loaded.find(hash);
    return found == m_loaded.end() ? nullptr : found->second.get();
}

LoadedKernel KernelLoader::Request(const KernelCode& code)
{
    const std::lock_guard<std::mutex> lock(m_mutex);
    if (const IKernel* const loaded = FindLoaded(code.hash))
        return MakeReady(loaded);

    const auto pending = m_pending.find(code.hash);
    const bool is_pending = pending != m_pending.end();
    const std::shared_ptr<PendingLoad> load = is_pending ? pending->second : AddPending(code);
    const auto preload = std::find(m_preloads.begin(), m_preloads.end(), load);
    if (preload != m_preloads.end())
        m_preloads.erase(preload);
    else if (is_pending)
        return load->result;

    m_urgent.push_back(load);
    if (m_idle_count < m_urgent.size())
        AddWorker();
    m_wake.notify_all();
    return load->result;
}

std::shared_ptr<KernelLoader::PendingLoad> KernelLoader::AddPending(const HeldKernelCode& code)
{
    auto load = std::make_shared<PendingLoad>(code);
    load->timing.next_report = m_options.first_report_delay;
    m_pending.emplace(code.code.hash, load);
    return load;
}

std::shared_ptr<KernelLoader::PendingLoad> KernelLoader::FindOrQueue(const HeldKernelCode& code)
{
    const auto pending = m_pending.find(code.code.hash);
    if (pending != m_pending.end())
        return pending->second;

    const std::shared_ptr<PendingLoad> load = AddPending(code);
    m_preloads.push_back(load);
    AddPreloadWorker();
    m_wake.notify_all();
    return load;
}

void KernelLoader::Follow(const HeldKernelCode& code, std::promise<const IKernel*> follower)
{
    if (const IKernel* const loaded = FindLoaded(code.code.hash))
        follower.set_value(loaded);
    else
        FindOrQueue(code)->followers.push_back(std::move(follower));
}

void KernelLoader::AddWorker()
{
    m_workers.emplace_back([this] { Work(); });
}

void KernelLoader::AddPreloadWorker()
{
    const size_t waiting_count = m_preloads.size() + (CanGenerate() ? 1 : 0);
    const bool needs_worker = !m_is_stopping && m_idle_count < waiting_count;
    if (needs_worker && m_workers.size() < static_cast<size_t>(m_options.preload_limit))
        AddWorker();
}

bool KernelLoader::CanGenerate() const
{
    return !m_codes.empty() && !m_generating;
}

bool KernelLoader::HasWork() const
{
    const bool has_preload = !m_preloads.empty() || CanGenerate();
    return !m_urgent.empty() || (has_preload && m_running_count < m_options.preload_limit);
}

std::shared_ptr<KernelLoader::PendingLoad> KernelLoader::TakeNext()
{
    LoadQueue& queue = m_urgent.empty() ? m_preloads : m_urgent;
    std::shared_ptr<PendingLoad> load = std::move(queue.front());
    queue.pop_front();
    return load;
}

void KernelLoader::Work()
{
    std::unique_lock<std::mutex> lock(m_mutex);
    while (true)
    {
        ++m_idle_count;
        m_wake.wait(lock, [this] { return m_is_stopping || HasWork(); });
        --m_idle_count;
        if (m_is_stopping)
            return;

        ++m_running_count;
        if (m_urgent.empty() && m_preloads.empty())
            GenerateNext(lock);
        else
            RunNext(lock);
        --m_running_count;
        m_wake.notify_all();
    }
}

void KernelLoader::RunNext(std::unique_lock<std::mutex>& lock)
{
    const std::shared_ptr<PendingLoad> load = TakeNext();
    load->timing.start = Clock::now();

    lock.unlock();
    const KernelCode& code = load->code.code;
    LogDeferral deferral;
    std::unique_ptr<IKernel> kernel;
    std::exception_ptr failure;
    try
    {
        m_reports.RegisterKernel(code);
        kernel = m_device.CreateKernel(code);
    }
    catch (...)
    {
        failure = std::current_exception();
    }
    lock.lock();

    KeepMessages(deferral);
    ReportEnd(code.name, failure ? "failed to compile" : "finished compiling", load->timing);

    m_pending.erase(code.hash);
    load->followers.push_back(std::move(load->promise));
    if (failure)
    {
        for (std::promise<const IKernel*>& follower : load->followers)
            follower.set_exception(failure);
        return;
    }
    const IKernel* const loaded = kernel.get();
    m_loaded.emplace(code.hash, std::move(kernel));
    for (std::promise<const IKernel*>& follower : load->followers)
        follower.set_value(loaded);
}

void KernelLoader::GenerateNext(std::unique_lock<std::mutex>& lock)
{
    const std::shared_ptr<PendingCode> pending = std::move(m_codes.front());
    m_codes.pop_front();
    pending->timing.start = Clock::now();
    m_generating = pending;

    lock.unlock();
    LogDeferral deferral;
    std::optional<HeldKernelCode> code;
    std::exception_ptr failure;
    try
    {
        code = pending->code.generate();
    }
    catch (...)
    {
        failure = std::current_exception();
    }
    lock.lock();

    m_generating.reset();
    KeepMessages(deferral);
    ReportEnd(
        pending->code.name,
        failure ? "failed to generate code" : "finished generating code",
        pending->timing
    );
    if (failure)
        pending->promise.set_exception(failure);
    else
        Follow(*code, std::move(pending->promise));
    if (CanGenerate())
        AddPreloadWorker();
}

void KernelLoader::KeepMessages(LogDeferral& deferral)
{
    for (LogMessage& message : deferral.TakeMessages())
        m_messages.push_back(std::move(message));
}

void KernelLoader::ReportEnd(const std::string& name, const char* outcome, const Timing& timing)
{
    if (!timing.is_reported)
        return;
    m_messages.push_back(
        {LogLevel::Info,
         FormatText(
             "Kernel {} {} on device '{}' after {} s",
             name,
             outcome,
             m_alias,
             ToSeconds(Clock::now() - *timing.start)
         )}
    );
}

void KernelLoader::ReportIfSlow(const std::string& name, const char* activity, Timing& timing)
{
    const Clock::time_point now = Clock::now();
    const bool is_due = timing.start && now - *timing.start >= timing.next_report;
    if (!is_due)
        return;

    m_messages.push_back(
        {LogLevel::Info,
         FormatText(
             "Kernel {} is still {} on device '{}' after {} s",
             name,
             activity,
             m_alias,
             ToSeconds(now - *timing.start)
         )}
    );
    timing.next_report *= 2;
    timing.is_reported = true;
}

void KernelLoader::ReportSlowLoads()
{
    {
        const std::lock_guard<std::mutex> lock(m_mutex);
        for (const auto& [hash, load] : m_pending)
            ReportIfSlow(load->code.code.name, "compiling", load->timing);
        if (m_generating)
            ReportIfSlow(m_generating->code.name, "generating code", m_generating->timing);
    }
    DeliverMessages();
}

void KernelLoader::DeliverMessages()
{
    std::vector<LogMessage> messages;
    {
        const std::lock_guard<std::mutex> lock(m_mutex);
        messages.swap(m_messages);
    }
    for (const LogMessage& message : messages)
        Log(message);
}

}  // namespace chrono_compute
