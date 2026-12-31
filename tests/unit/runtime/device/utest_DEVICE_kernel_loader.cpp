// SPDX-License-Identifier: BSD-3-Clause

#include <chrono>
#include <condition_variable>
#include <cstdint>
#include <future>
#include <map>
#include <memory>
#include <mutex>
#include <string>
#include <thread>
#include <vector>

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/core/Logger.h"
#include "chrono_compute/runtime/device/InternalMemory.h"
#include "chrono_compute/runtime/device/KernelLoader.h"
#include "chrono_compute/runtime/device/KernelReports.h"
#include "support/DeviceTest.h"
#include "support/ForwardingDevice.h"

using namespace chrono_compute;

namespace {

class NamedKernel : public IKernel {
  public:
    explicit NamedKernel(std::string name)
        : m_name(std::move(name))
    {
    }

    const std::string& GetName() const override
    {
        return m_name;
    }

    size_t GetParameterSize() const override
    {
        return 0;
    }

  private:
    std::string m_name;
};

class GatedDevice : public ForwardingDevice {
  public:
    using ForwardingDevice::ForwardingDevice;

    std::unique_ptr<IKernel> CreateKernel(const KernelCode& code) override
    {
        const std::string name = code.name;
        std::shared_future<void> gate;
        {
            const std::lock_guard<std::mutex> lock(m_mutex);
            m_started.push_back(name);
            const auto found = m_gates.find(name);
            if (found != m_gates.end())
                gate = found->second.get_future().share();
        }
        m_changed.notify_all();

        if (gate.valid())
            gate.get();
        LogWarning("Compiled {}", name);
        return std::make_unique<NamedKernel>(name);
    }

    void Gate(const std::string& name)
    {
        const std::lock_guard<std::mutex> lock(m_mutex);
        m_gates[name];
    }

    void Open(const std::string& name)
    {
        const std::lock_guard<std::mutex> lock(m_mutex);
        m_gates.at(name).set_value();
    }

    void Fail(const std::string& name)
    {
        const std::lock_guard<std::mutex> lock(m_mutex);
        m_gates.at(name).set_exception(std::make_exception_ptr(DriverError("Broken {}", name)));
    }

    void Ungate(const std::string& name)
    {
        const std::lock_guard<std::mutex> lock(m_mutex);
        m_gates.erase(name);
    }

    std::vector<std::string> WaitForStarts(size_t count)
    {
        std::unique_lock<std::mutex> lock(m_mutex);
        m_changed.wait(lock, [&] { return m_started.size() >= count; });
        return m_started;
    }

  private:
    std::mutex m_mutex;
    std::condition_variable m_changed;
    std::map<std::string, std::promise<void>> m_gates;
    std::vector<std::string> m_started;
};

KernelCode MakeCode(const char* name)
{
    KernelCode code = {};
    code.name = name;
    code.hash = std::hash<std::string>()(name);
    return code;
}

class DEVICE_kernel_loader : public DeviceTest {
  protected:
    static KernelLoaderOptions LimitPreloads(int32_t limit)
    {
        KernelLoaderOptions options;
        options.preload_limit = limit;
        return options;
    }

    GatedDevice m_backend{GetDevice().GetAlias()};
    InternalMemory m_internal_memory{m_backend};
    KernelReports m_reports{m_backend, m_internal_memory};
};

}  // namespace

TEST_F(DEVICE_kernel_loader, loads_other_kernels_while_one_compiles)
{
    KernelLoader loader("gated", m_backend, m_reports);
    loader.Load(MakeCode("ready"));
    m_backend.Gate("slow");
    const LoadedKernel slow = loader.Preload(MakeCode("slow"));
    m_backend.WaitForStarts(2);

    EXPECT_EQ(loader.Load(MakeCode("ready")).GetName(), "ready");
    EXPECT_EQ(loader.Load(MakeCode("other")).GetName(), "other");

    m_backend.Open("slow");
    EXPECT_EQ(loader.Wait(slow).GetName(), "slow");
}

TEST_F(DEVICE_kernel_loader, shares_one_compile_between_threads)
{
    KernelLoader loader("gated", m_backend, m_reports);
    m_backend.Gate("shared");
    const auto load = [&] { return &loader.Load(MakeCode("shared")); };
    std::future<const IKernel*> first = std::async(std::launch::async, load);
    std::future<const IKernel*> second = std::async(std::launch::async, load);
    m_backend.WaitForStarts(1);
    m_backend.Open("shared");

    EXPECT_EQ(first.get(), second.get());
    EXPECT_EQ(m_backend.WaitForStarts(1).size(), 1u);
}

TEST_F(DEVICE_kernel_loader, starts_a_needed_kernel_before_queued_preloads)
{
    KernelLoader loader("gated", m_backend, m_reports, LimitPreloads(1));
    m_backend.Gate("first");
    const LoadedKernel first = loader.Preload(MakeCode("first"));
    const LoadedKernel queued = loader.Preload(MakeCode("queued"));
    loader.Preload(MakeCode("needed"));
    m_backend.WaitForStarts(1);

    loader.Load(MakeCode("needed"));
    const KernelProgress progress = loader.GetProgress();
    ASSERT_EQ(progress.loading.size(), 1u);
    EXPECT_EQ(progress.loading[0].name, "first");
    EXPECT_EQ(progress.queued_count, 1);
    EXPECT_EQ(progress.loaded_count, 1);

    m_backend.Open("first");
    loader.Wait(first);
    loader.Wait(queued);
    EXPECT_EQ(m_backend.WaitForStarts(3), (std::vector<std::string>{"first", "needed", "queued"}));
}

TEST_F(DEVICE_kernel_loader, generates_code_on_a_worker_and_then_compiles_it)
{
    KernelLoader loader("gated", m_backend, m_reports);
    std::promise<void> gate;
    const auto generate = [&] {
        gate.get_future().get();
        return HeldKernelCode(MakeCode("generated"));
    };
    m_backend.Gate("generated");
    const LoadedKernel generated = loader.Preload(DeferredKernelCode{"deferred", generate});
    EXPECT_EQ(loader.Load(MakeCode("other")).GetName(), "other");

    while (loader.GetProgress().loading.empty())
        std::this_thread::yield();
    const LoadingKernel generating = loader.GetProgress().loading.at(0);
    EXPECT_EQ(generating.name, "deferred");
    EXPECT_EQ(generating.stage, KernelStage::Generating);

    gate.set_value();
    m_backend.WaitForStarts(2);
    const LoadingKernel compiling = loader.GetProgress().loading.at(0);
    EXPECT_EQ(compiling.name, "generated");
    EXPECT_EQ(compiling.stage, KernelStage::Compiling);

    m_backend.Open("generated");
    EXPECT_EQ(&loader.Wait(generated), &loader.Load(MakeCode("generated")));
}

TEST_F(DEVICE_kernel_loader, generates_every_request_and_compiles_equal_code_once)
{
    KernelLoader loader("gated", m_backend, m_reports, LimitPreloads(2));
    std::vector<LoadedKernel> requested;
    for (int request = 0; request < 5; ++request)
        requested.push_back(loader.Preload(
            DeferredKernelCode{"deferred", [] { return HeldKernelCode(MakeCode("same")); }}
        ));

    for (const LoadedKernel& kernel : requested)
        EXPECT_EQ(&loader.Wait(kernel), &loader.Wait(requested[0]));
    EXPECT_EQ(m_backend.WaitForStarts(1), std::vector<std::string>{"same"});
}

TEST_F(DEVICE_kernel_loader, closes_while_a_worker_generates_code)
{
    constexpr int attempt_count = 100;
    for (int attempt = 0; attempt < attempt_count; ++attempt)
    {
        std::promise<void> started;
        KernelLoader loader("gated", m_backend, m_reports);
        const auto generate = [&started] {
            started.set_value();
            std::this_thread::yield();
            return HeldKernelCode(MakeCode("late"));
        };
        loader.Preload(DeferredKernelCode{"deferred", generate});
        loader.Preload(DeferredKernelCode{"queued", [] {
                                              return HeldKernelCode(MakeCode("queued"));
                                          }});
        started.get_future().get();
    }
}

TEST_F(DEVICE_kernel_loader, passes_on_failures_to_generate_and_to_compile)
{
    KernelLoader loader("gated", m_backend, m_reports);
    const auto fail = []() -> HeldKernelCode { throw ArgumentError("No such type"); };
    EXPECT_THROW(loader.Wait(loader.Preload(DeferredKernelCode{"wrong", fail})), ArgumentError);

    m_backend.Gate("broken");
    m_backend.Fail("broken");
    const auto generate = [] { return HeldKernelCode(MakeCode("broken")); };
    EXPECT_THROW(loader.Wait(loader.Preload(DeferredKernelCode{"broken", generate})), DriverError);
}

TEST_F(DEVICE_kernel_loader, passes_a_failure_to_every_waiter_and_tries_again_later)
{
    KernelLoader loader("gated", m_backend, m_reports);
    m_backend.Gate("broken");
    const LoadedKernel first = loader.Preload(MakeCode("broken"));
    const LoadedKernel second = loader.Preload(MakeCode("broken"));
    m_backend.WaitForStarts(1);
    m_backend.Fail("broken");

    EXPECT_THROW(loader.Wait(first), DriverError);
    EXPECT_THROW(loader.Wait(second), DriverError);

    m_backend.Ungate("broken");
    EXPECT_EQ(loader.Load(MakeCode("broken")).GetName(), "broken");
}

TEST_F(DEVICE_kernel_loader, writes_logs_from_the_waiting_thread)
{
    class ThreadLogger : public Logger {
      public:
        void Debug(const std::string&) override {}
        void Info(const std::string&) override {}
        void Error(const std::string&) override {}
        void Warning(const std::string&) override
        {
            threads.push_back(std::this_thread::get_id());
        }

        std::vector<std::thread::id> threads;
    };
    KernelLoader loader("gated", m_backend, m_reports);
    const std::shared_ptr<Logger> previous = GetLogger();
    const auto logger = std::make_shared<ThreadLogger>();
    SetLogger(logger);

    loader.Load(MakeCode("logged"));

    SetLogger(previous);
    EXPECT_EQ(logger->threads, std::vector<std::thread::id>{std::this_thread::get_id()});
}

TEST_F(DEVICE_kernel_loader, reports_a_compile_that_takes_long)
{
    KernelLoaderOptions options;
    options.first_report_delay = std::chrono::milliseconds(1);
    KernelLoader loader("gated", m_backend, m_reports, options);
    m_backend.Gate("slow");

    class OpeningLogger : public Logger {
      public:
        explicit OpeningLogger(GatedDevice& device)
            : m_device(device)
        {
        }

        void Debug(const std::string&) override {}
        void Warning(const std::string&) override {}
        void Error(const std::string&) override {}
        void Info(const std::string& message) override
        {
            if (messages.empty())
                m_device.Open("slow");
            messages.push_back(message);
        }

        std::vector<std::string> messages;

      private:
        GatedDevice& m_device;
    };
    const std::shared_ptr<Logger> previous = GetLogger();
    const auto logger = std::make_shared<OpeningLogger>(m_backend);
    SetLogger(logger);

    loader.Load(MakeCode("slow"));

    SetLogger(previous);
    ASSERT_GE(logger->messages.size(), 2u);
    EXPECT_THAT(
        logger->messages.front(),
        ::testing::HasSubstr("Kernel slow is still compiling on device 'gated'")
    );
    EXPECT_THAT(
        logger->messages.back(),
        ::testing::HasSubstr("Kernel slow finished compiling on device 'gated'")
    );
}
