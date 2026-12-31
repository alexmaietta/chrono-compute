// SPDX-License-Identifier: BSD-3-Clause

#include <string>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/core/Error.h"

using namespace chrono_compute;

TEST(CORE_error, fills_each_slot_with_the_next_value)
{
    const ArgumentError error("Copying {} bytes into {} at {}", 4, std::string("a buffer"), 1.5);

    EXPECT_STREQ(error.what(), "Copying 4 bytes into a buffer at 1.5");
}

TEST(CORE_error, keeps_a_message_without_values)
{
    const Error error("A message with no values");

    EXPECT_STREQ(error.what(), "A message with no values");
}
