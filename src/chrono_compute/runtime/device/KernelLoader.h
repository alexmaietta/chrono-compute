// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <deque>
#include <future>
#include <memory>
#include <mutex>
#include <optional>
#include <string>
#include <thread>
#include <unordered_map>
#include <vector>

#include "chrono_compute/runtime/backends/IDevice.h"
#include "chrono_compute/runtime/core/Logger.h"
#include "chrono_compute/runtime/device/KernelLoad.h"

namespace chrono_compute {

class KernelReports;

struct KernelLoaderOptions {
    int32_t preload_limit = 4;
    std::chrono::nanoseconds first_report_delay = std::chrono::seconds(5);
};

class KernelLoader {
  public:
    KernelLoader(
        std::string device_alias,
        IDevice& device,
        KernelReports& reports,
        const KernelLoaderOptions& options = {}
    );
    ~KernelLoader();

    KernelLoader(const KernelLoader&) = delete;
    KernelLoader& operator=(const KernelLoader&) = delete;

    const IKernel& Load(const KernelCode& code);
    LoadedKernel Preload(const HeldKernelCode& code);
    LoadedKernel Preload(const DeferredKernelCode& code);
    const IKernel& Wait(const LoadedKernel& kernel);
    KernelProgress GetProgress();

  private:
    using Clock = std::chrono::steady_clock;

    struct Timing {
        std::optional<Clock::time_point> start;
        std::chrono::nanoseconds next_report;
        bool is_reported = false;
    };

    struct PendingLoad {
        explicit PendingLoad(const HeldKernelCode& held_code);

        HeldKernelCode code;
        std::promise<const IKernel*> promise;
        LoadedKernel result;
        std::vector<std::promise<const IKernel*>> followers;
        Timing timing;
    };

    struct PendingCode {
        DeferredKernelCode code;
        std::promise<const IKernel*> promise;
        Timing timing;
    };

    using LoadQueue = std::deque<std::shared_ptr<PendingLoad>>;

    const IKernel* FindLoaded(uint64_t hash) const;
    LoadedKernel Request(const KernelCode& code);
    std::shared_ptr<PendingLoad> AddPending(const HeldKernelCode& code);
    std::shared_ptr<PendingLoad> FindOrQueue(const HeldKernelCode& code);
    void Follow(const HeldKernelCode& code, std::promise<const IKernel*> follower);
    void AddWorker();
    void AddPreloadWorker();
    bool CanGenerate() const;
    bool HasWork() const;
    std::shared_ptr<PendingLoad> TakeNext();
    void Work();
    void RunNext(std::unique_lock<std::mutex>& lock);
    void GenerateNext(std::unique_lock<std::mutex>& lock);
    void KeepMessages(LogDeferral& deferral);
    void ReportSlowLoads();
    void ReportIfSlow(const std::string& name, const char* activity, Timing& timing);
    void ReportEnd(const std::string& name, const char* outcome, const Timing& timing);
    void DeliverMessages();

    const std::string m_alias;
    IDevice& m_device;
    KernelReports& m_reports;
    const KernelLoaderOptions m_options;

    std::mutex m_mutex;
    std::condition_variable m_wake;
    std::unordered_map<uint64_t, std::unique_ptr<IKernel>> m_loaded;
    std::unordered_map<uint64_t, std::shared_ptr<PendingLoad>> m_pending;
    LoadQueue m_urgent;
    LoadQueue m_preloads;
    std::deque<std::shared_ptr<PendingCode>> m_codes;
    std::shared_ptr<PendingCode> m_generating;
    std::vector<LogMessage> m_messages;
    int32_t m_running_count = 0;
    size_t m_idle_count = 0;
    bool m_is_stopping = false;
    std::vector<std::thread> m_workers;
};

}  // namespace chrono_compute
