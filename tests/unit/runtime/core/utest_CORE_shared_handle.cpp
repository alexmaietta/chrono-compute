// SPDX-License-Identifier: BSD-3-Clause

#include <optional>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/core/SharedHandle.h"
#include "support/NativeHandles.h"

using namespace chrono_compute;

TEST(CORE_shared_handle, duplicates_outlive_the_original)
{
    std::optional<SharedHandle> original(OpenNativeHandle());
    const NativeSharedHandle handle = original->Get();
    const SharedHandle copy = original->Duplicate();

    original.reset();

    EXPECT_FALSE(IsOpen(handle));
    EXPECT_TRUE(IsOpen(copy.Get()));
}

TEST(CORE_shared_handle, cannot_duplicate_a_released_handle)
{
    SharedHandle original(OpenNativeHandle());
    const SharedHandle owner(original.Release());

    EXPECT_THROW(original.Duplicate(), DriverError);
}
