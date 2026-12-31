// SPDX-License-Identifier: BSD-3-Clause

#include <chrono>
#include <cstdint>
#include <memory>
#include <optional>
#include <string>
#include <thread>
#include <utility>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Buffer.h"
#include "chrono_compute/runtime/device/Device.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "support/Environment.h"
#include "support/ForwardingDevice.h"

using namespace chrono_compute;

namespace {

constexpr const char* stall_variable = "CHRONO_COMPUTE_GPU_STALL_SECONDS";

enum class Fault { None, Stall, Slowdown, Loss };

struct ScriptedState {
    Fault fault = Fault::None;
    int waits_until_done = 0;
    bool is_freed = false;
};

class ScriptedFence : public IFence {
  public:
    explicit ScriptedFence(std::shared_ptr<ScriptedState> state)
        : m_state(std::move(state))
    {
    }

    uint64_t GetCompletedValue() const override
    {
        return m_completed;
    }

    bool WaitFor(uint64_t value, std::chrono::nanoseconds timeout) const override
    {
        if (m_completed >= value)
            return true;

        std::this_thread::sleep_for(timeout);
        const bool is_done = m_state->fault == Fault::Slowdown && --m_state->waits_until_done <= 0;
        if (is_done)
            m_completed = value;
        return is_done;
    }

    void Signal(uint64_t value) override
    {
        m_completed = value;
    }

    SharedHandle Share() const override
    {
        throw UnsupportedError("Scripted fences are not shared");
    }

  private:
    std::shared_ptr<ScriptedState> m_state;
    mutable uint64_t m_completed = 0;
};

class TickingFence : public ScriptedFence {
  public:
    using ScriptedFence::ScriptedFence;

    uint64_t GetCompletedValue() const override
    {
        return ++m_ticks;
    }

  private:
    mutable uint64_t m_ticks = 0;
};

class ScriptedQueue : public IQueue {
  public:
    ScriptedQueue(std::shared_ptr<ScriptedState> state, const QueueDesc& desc)
        : m_state(std::move(state)),
          m_desc(desc)
    {
    }

    QueueKind GetKind() const override
    {
        return m_desc.kind;
    }

    int GetPriority() const override
    {
        return m_desc.priority;
    }

    QueueAccess GetAccess() const override
    {
        return m_desc.access;
    }

    void Wait(const IFence&, uint64_t) override {}

    void Submit(ICommandList&, IFence& fence, uint64_t signal_value) override
    {
        if (m_state->fault == Fault::Loss)
            throw DeviceLostError("The driver lost the device");
        if (m_state->fault == Fault::None)
            fence.Signal(signal_value);
    }

  private:
    std::shared_ptr<ScriptedState> m_state;
    QueueDesc m_desc;
};

class ScriptedDevice : public ForwardingDevice {
  public:
    explicit ScriptedDevice(std::shared_ptr<ScriptedState> state)
        : ForwardingDevice("cpu"),
          m_state(std::move(state))
    {
    }

    ~ScriptedDevice() override
    {
        m_state->is_freed = true;
    }

    std::unique_ptr<IQueue> CreateQueue(const QueueDesc& desc) override
    {
        return std::make_unique<ScriptedQueue>(m_state, desc);
    }

    std::unique_ptr<IFence> CreateFence() override
    {
        return std::make_unique<ScriptedFence>(m_state);
    }

  private:
    std::shared_ptr<ScriptedState> m_state;
};

class DEVICE_health : public ::testing::Test {
  protected:
    void SetUp() override
    {
        SetEnvironment(stall_variable, "0.01");
        m_device = RegisterDevice("scripted", std::make_unique<ScriptedDevice>(m_state));
    }

    void TearDown() override
    {
        m_device.reset();
        ClearEnvironment(stall_variable);
    }

    void Work() const
    {
        const uint32_t value = 1;
        const Buffer buffer(*m_device, sizeof(value));
        buffer.Write(0, &value, sizeof(value), m_device->GetStream());
        m_device->Synchronize();
    }

    std::shared_ptr<ScriptedState> m_state = std::make_shared<ScriptedState>();
    std::optional<Device> m_device;
};

}  // namespace

TEST_F(DEVICE_health, loses_a_device_that_finishes_nothing_and_never_waits_for_it_again)
{
    m_state->fault = Fault::Stall;

    EXPECT_THROW(Work(), DeviceLostError);
    EXPECT_TRUE(m_device->IsLost());

    SetEnvironment(stall_variable, "0");
    EXPECT_THROW(m_device->Synchronize(), DeviceLostError);
    EXPECT_THROW(Work(), DeviceLostError);
}

TEST_F(DEVICE_health, waits_past_the_limit_while_other_work_finishes)
{
    m_state->fault = Fault::Slowdown;
    m_state->waits_until_done = 6;
    const auto other = std::make_shared<TickingFence>(m_state);
    m_device->GetStream().WaitFence({other, ~uint64_t{0}});

    EXPECT_NO_THROW(Work());
    EXPECT_FALSE(m_device->IsLost());
}

TEST_F(DEVICE_health, remembers_a_loss_the_driver_reports)
{
    m_state->fault = Fault::Loss;

    EXPECT_THROW(Work(), DeviceLostError);
    m_state->fault = Fault::None;
    EXPECT_THROW(Work(), DeviceLostError);
    EXPECT_TRUE(m_device->IsLost());
}

TEST_F(DEVICE_health, keeps_retired_resources_when_a_lost_device_refuses_work)
{
    m_state->fault = Fault::Stall;
    EXPECT_THROW(Work(), DeviceLostError);
    auto resource = std::make_shared<int>(0);
    const std::weak_ptr<int> watched = resource;

    m_device->RetireResource(std::move(resource));
    EXPECT_THROW(Work(), DeviceLostError);

    EXPECT_FALSE(watched.expired());
}

TEST_F(DEVICE_health, frees_a_healthy_device_and_leaves_a_lost_one_unfreed)
{
    Work();
    m_device.reset();
    EXPECT_TRUE(m_state->is_freed);

    m_state->is_freed = false;
    m_device = RegisterDevice("scripted", std::make_unique<ScriptedDevice>(m_state));
    m_state->fault = Fault::Stall;
    EXPECT_THROW(Work(), DeviceLostError);
    m_device.reset();
    EXPECT_FALSE(m_state->is_freed);
}

TEST_F(DEVICE_health, rejects_a_limit_that_is_not_a_number)
{
    SetEnvironment(stall_variable, "soon");

    EXPECT_THROW(ScriptedFence(m_state).Wait(1), ArgumentError);
}
