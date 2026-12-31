// SPDX-License-Identifier: BSD-3-Clause

#include <cstdint>
#include <limits>
#include <memory>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/backends/BackendRegistry.h"
#include "chrono_compute/runtime/backends/cpu/CpuCommandList.h"
#include "chrono_compute/runtime/core/Error.h"

using namespace chrono_compute;

class BACKENDS_cpu_device : public testing::Test {
  protected:
    void Submit(ICommandList& commands)
    {
        queue->Submit(commands, *fence, ++submitted);
        fence->Wait(submitted);
    }

    std::unique_ptr<IDevice> device = CreateBackendDevice("cpu");
    std::unique_ptr<IQueue> queue =
        device->CreateQueue({QueueKind::Compute, 0, QueueAccess::Shared});
    std::unique_ptr<IFence> fence = device->CreateFence();
    uint64_t submitted = 0;
};

TEST_F(BACKENDS_cpu_device, replays_tasks_in_the_order_they_were_recorded)
{
    const std::unique_ptr<IBuffer> buffer = device->CreateBuffer({8, MemoryType::DeviceLocal});
    CpuCommandList commands(QueueKind::Compute);
    int32_t* const values = reinterpret_cast<int32_t*>(buffer->GetDeviceAddress());
    values[0] = 1;
    values[1] = 0;

    commands.RunTask([=](CpuPool&) { values[0] *= 3; });
    commands.CopyBuffer({*buffer, 0, *buffer, 4, 4});
    commands.RunTask([=](CpuPool&) { values[0] += 1; });
    Submit(commands);
    Submit(commands);

    EXPECT_EQ(values[0], 13);
    EXPECT_EQ(values[1], 12);
}

TEST_F(BACKENDS_cpu_device, skips_tasks_whose_predicate_is_zero_when_they_run)
{
    const std::unique_ptr<IBuffer> predicate = device->CreateBuffer({4, MemoryType::DeviceLocal});
    CpuCommandList commands(QueueKind::Compute);
    int32_t run_count = 0;
    int32_t end_count = 0;
    commands.BeginConditionalDispatch({*predicate, 0});
    commands.RunTask([&](CpuPool&) { ++run_count; });
    commands.EndConditionalDispatch();
    commands.RunTask([&](CpuPool&) { ++end_count; });

    for (const uint32_t is_met : {0u, 1u, 0u})
    {
        predicate->Write(0, &is_met, sizeof(is_met));
        Submit(commands);
    }

    EXPECT_EQ(run_count, 1);
    EXPECT_EQ(end_count, 3);
}

TEST_F(BACKENDS_cpu_device, names_the_kernel_that_has_no_cpu_version)
{
    KernelCode code = {};
    code.name = "TraceEverything";

    try
    {
        device->CreateKernel(code);
        FAIL() << "The kernel was created without any CPU code";
    }
    catch (const UnsupportedError& error)
    {
        EXPECT_STREQ(error.what(), "TraceEverything has no CPU version");
    }
}

TEST_F(BACKENDS_cpu_device, reads_only_timestamps_that_were_recorded)
{
    const std::unique_ptr<ITimestamp> first = device->CreateTimestamp();
    const std::unique_ptr<ITimestamp> second = device->CreateTimestamp();
    CpuCommandList commands(QueueKind::Compute);
    commands.WriteTimestamp(*first);
    commands.WriteTimestamp(*second);

    EXPECT_THROW(first->ReadNanoseconds(), ArgumentError);
    Submit(commands);
    EXPECT_LE(first->ReadNanoseconds(), second->ReadNanoseconds());
}

TEST_F(BACKENDS_cpu_device, reports_running_out_of_memory)
{
    constexpr size_t impossible_size = std::numeric_limits<size_t>::max() / 4;
    EXPECT_THROW(
        device->CreateBuffer({impossible_size, MemoryType::DeviceLocal}), OutOfMemoryError
    );
}
