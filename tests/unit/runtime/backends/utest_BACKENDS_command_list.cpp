// SPDX-License-Identifier: BSD-3-Clause

#include <memory>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/backends/IBuffer.h"
#include "chrono_compute/runtime/backends/ICommandList.h"
#include "chrono_compute/runtime/backends/IDevice.h"
#include "chrono_compute/runtime/backends/IFence.h"
#include "chrono_compute/runtime/backends/IQueue.h"
#include "chrono_compute/runtime/backends/ITimestamp.h"
#include "chrono_compute/runtime/core/Error.h"
#include "support/DeviceTest.h"

using namespace chrono_compute;

using BACKENDS_command_list = DeviceTest;

TEST_F(BACKENDS_command_list, records_only_dispatches_inside_a_conditional_dispatch)
{
    IDevice& backend = GetDevice().GetBackend();
    const std::unique_ptr<IBuffer> buffer = backend.CreateBuffer({16, MemoryType::DeviceLocal});
    const std::unique_ptr<ITimestamp> timestamp = backend.CreateTimestamp();
    const std::unique_ptr<ICommandList> commands =
        backend.CreateCommandList(QueueKind::Compute, CommandListUsage::Once);

    commands->BeginConditionalDispatch({*buffer, 0});

    EXPECT_THROW(commands->CopyBuffer({*buffer, 0, *buffer, 8, 4}), UnsupportedError);
    EXPECT_THROW(commands->WriteTimestamp(*timestamp), UnsupportedError);
    EXPECT_THROW(commands->BeginConditionalDispatch({*buffer, 4}), ArgumentError);
}

TEST_F(BACKENDS_command_list, rejects_predicates_off_their_alignment_or_buffer)
{
    IDevice& backend = GetDevice().GetBackend();
    const std::unique_ptr<IBuffer> buffer = backend.CreateBuffer({8, MemoryType::DeviceLocal});
    const std::unique_ptr<ICommandList> commands =
        backend.CreateCommandList(QueueKind::Compute, CommandListUsage::Once);

    EXPECT_THROW(commands->BeginConditionalDispatch({*buffer, 2}), ArgumentError);
    EXPECT_THROW(commands->BeginConditionalDispatch({*buffer, 8}), ArgumentError);
    EXPECT_THROW(commands->EndConditionalDispatch(), ArgumentError);
}

TEST_F(BACKENDS_command_list, reads_timestamps_only_once_their_commands_are_submitted)
{
    IDevice& backend = GetDevice().GetBackend();
    const std::unique_ptr<IQueue> queue =
        backend.CreateQueue({QueueKind::Compute, 0, QueueAccess::Shared});
    const std::unique_ptr<IFence> fence = backend.CreateFence();
    const std::unique_ptr<ITimestamp> timestamp = backend.CreateTimestamp();
    const std::unique_ptr<ICommandList> commands =
        backend.CreateCommandList(QueueKind::Compute, CommandListUsage::Once);
    EXPECT_THROW(timestamp->ReadNanoseconds(), ArgumentError);

    commands->WriteTimestamp(*timestamp);
    EXPECT_THROW(timestamp->ReadNanoseconds(), ArgumentError);

    queue->Submit(*commands, *fence, 1);
    fence->Wait(1);
    EXPECT_NO_THROW(timestamp->ReadNanoseconds());
}
