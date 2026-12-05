// SPDX-License-Identifier: BSD-3-Clause
#include <string>

#include <gtest/gtest.h>

#include "chrono_compute/util/error.h"

namespace chrono_compute::util {
namespace {

TEST(ErrorTest, CarriesItsMessage) {
    EXPECT_STREQ(Error(std::string("plain")).what(), "plain");
}

TEST(ErrorTest, SpecializedErrorsAreErrors) {
    EXPECT_THROW(throw UnsupportedError("a feature is missing"), Error);
    EXPECT_THROW(throw DeviceLostError("lost"), Error);
    EXPECT_THROW(throw OutOfMemoryError("full"), Error);
    EXPECT_STREQ(UnsupportedError("a feature is missing").what(), "a feature is missing");
}

TEST(ErrorTest, UnimplementedWorkIsUnsupported) {
    try {
        ThrowUnimplemented("Texture::Export");
    } catch (const UnsupportedError& error) {
        EXPECT_STREQ(error.what(), "Texture::Export isn't implemented yet");
        return;
    }
    ADD_FAILURE() << "ThrowUnimplemented returned";
}

} // namespace
} // namespace chrono_compute::util
