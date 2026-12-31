// SPDX-License-Identifier: BSD-3-Clause

#include <gtest/gtest.h>

#include "chrono_compute/runtime/device/Operation.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "support/DeviceTest.h"

using namespace chrono_compute;

using DEVICE_operation = DeviceTest;

TEST_F(DEVICE_operation, holds_its_result_and_completes_with_its_event)
{
    const int answer = 42;
    const Operation<int> operation(answer, GetStream().RecordEvent());

    operation.Synchronize();

    EXPECT_TRUE(operation.IsComplete());
    EXPECT_TRUE(operation.GetEvent().IsComplete());
    EXPECT_EQ(operation.GetResult(), answer);
}
