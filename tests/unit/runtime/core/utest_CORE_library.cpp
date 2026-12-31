// SPDX-License-Identifier: BSD-3-Clause

#include <gmock/gmock.h>
#include <gtest/gtest.h>

#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/core/Library.h"

using namespace chrono_compute;

using testing::HasSubstr;
using testing::Property;
using testing::Throws;

TEST(CORE_library, names_what_it_cannot_load)
{
    const Library library(CHRONO_COMPUTE_TEST_LIBRARY);

    EXPECT_THAT(
        [] { Library("chrono_compute_missing_library"); },
        Throws<DriverError>(Property(&DriverError::what, HasSubstr("missing_library")))
    );
    EXPECT_THAT(
        [&] { library.GetSymbol("chrono_compute_missing_function"); },
        Throws<DriverError>(Property(&DriverError::what, HasSubstr("missing_function")))
    );
}
