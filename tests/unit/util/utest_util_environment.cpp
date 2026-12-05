// SPDX-License-Identifier: BSD-3-Clause
#include <optional>

#include <gtest/gtest.h>

#include "chrono_compute/util/environment.h"
#include "chrono_compute/util/error.h"
#include "support/support.h"

namespace chrono_compute::util {
namespace {

enum class Fruit { Apple, Pear, Plum };

constexpr Choice<Fruit> kFruits[] = {
    {"apple", Fruit::Apple}, {"pear", Fruit::Pear}, {"plum", Fruit::Plum}};

constexpr Choice<Fruit> kOneFruit[] = {{"apple", Fruit::Apple}};

constexpr const char* kName = "CHRONO_COMPUTE_TEST_FRUIT";

TEST(EnvironmentTest, ReadsVariablesAndTreatsMissingAsEmpty) {
    const test::ScopedEnvironment unset(kName, std::nullopt);
    EXPECT_EQ(ReadEnvironmentVariable(kName), "");

    const test::ScopedEnvironment set(kName, "Pear");
    EXPECT_EQ(ReadEnvironmentVariable(kName), "Pear");
}

TEST(EnvironmentTest, ChoicesAreEmptyWhenUnsetAndIgnoreCase) {
    const test::ScopedEnvironment unset(kName, std::nullopt);
    EXPECT_EQ(ReadEnvironmentChoice(kName, kFruits), std::nullopt);

    const test::ScopedEnvironment pear(kName, "PEAR");
    EXPECT_EQ(ReadEnvironmentChoice(kName, kFruits), Fruit::Pear);
}

TEST(EnvironmentTest, ChoiceNamesIgnoreCaseToo) {
    constexpr Choice<Fruit> kMixedCase[] = {{"Apple", Fruit::Apple}};
    const test::ScopedEnvironment apple(kName, "apple");

    EXPECT_EQ(ReadEnvironmentChoice(kName, kMixedCase), Fruit::Apple);
}

TEST(EnvironmentTest, UnknownChoicesListTheAlternatives) {
    const test::ScopedEnvironment kiwi(kName, "Kiwi");

    try {
        ReadEnvironmentChoice(kName, kFruits);
        FAIL();
    } catch (const Error& error) {
        EXPECT_STREQ(error.what(),
                     "CHRONO_COMPUTE_TEST_FRUIT is \"kiwi\"; it may be apple, pear or plum");
    }

    try {
        ReadEnvironmentChoice(kName, kOneFruit);
        FAIL();
    } catch (const Error& error) {
        EXPECT_STREQ(error.what(), "CHRONO_COMPUTE_TEST_FRUIT is \"kiwi\"; it may be apple");
    }
}

} // namespace
} // namespace chrono_compute::util
