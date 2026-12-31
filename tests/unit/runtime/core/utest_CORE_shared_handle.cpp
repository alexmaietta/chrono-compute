// SPDX-License-Identifier: BSD-3-Clause

#include <fcntl.h>

#include <optional>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/core/SharedHandle.h"

using namespace chrono_compute;

namespace {

bool IsOpen(int descriptor)
{
    return fcntl(descriptor, F_GETFD) != -1;
}

}  // namespace

TEST(CORE_shared_handle, duplicates_outlive_the_original)
{
    std::optional<SharedHandle> original(open("/dev/null", O_RDONLY));
    const int descriptor = original->Get();
    const SharedHandle copy = original->Duplicate();

    original.reset();

    EXPECT_FALSE(IsOpen(descriptor));
    EXPECT_TRUE(IsOpen(copy.Get()));
}

TEST(CORE_shared_handle, cannot_duplicate_a_released_handle)
{
    SharedHandle original(open("/dev/null", O_RDONLY));
    const SharedHandle owner(original.Release());

    EXPECT_THROW(original.Duplicate(), DriverError);
}
