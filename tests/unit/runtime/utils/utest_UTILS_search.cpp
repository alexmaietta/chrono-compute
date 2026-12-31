// SPDX-License-Identifier: BSD-3-Clause

#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "support/DeviceTest.h"
#include "utest_UTILS_search_kernels.h"

using namespace chrono_compute;

namespace {

using UTILS_search = DeviceTest;

}  // namespace

TEST_F(UTILS_search, finds_the_first_value_that_is_not_smaller)
{
    const Array<int32_t> values(std::vector<int32_t>{1, 3, 3, 7}, GetStream());
    const Array<int32_t> queries(std::vector<int32_t>{0, 1, 2, 3, 4, 8}, GetStream());
    const Array<int32_t, 2> found = Zeros<int32_t, 2>({6, 2}, GetStream());

    Launch(utils_test::FindLowerBounds, {6, 1, 1}, {values, queries, found}, GetStream());

    EXPECT_EQ(found.List(GetStream()), (std::vector<int32_t>{0, 1, 0, 1, 1, 1, 1, 1, 3, 3, 4, 3}));
}
