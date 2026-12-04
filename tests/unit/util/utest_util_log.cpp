// SPDX-License-Identifier: BSD-3-Clause
#include <cstdlib>
#include <optional>
#include <stdexcept>
#include <string>

#include <gtest/gtest.h>

#include "chrono_compute/util/log.h"
#include "support/support.h"

namespace chrono_compute::util {
namespace {

std::string LogToStderr(LogLevel level, const char* message) {
    testing::internal::CaptureStderr();
    Log(level, message);
    return testing::internal::GetCapturedStderr();
}

TEST(LogTest, PassesMessagesToTheSink) {
    const test::CapturedLog log(LogLevel::Debug);
    Log(LogLevel::Info, "2 devices");

    ASSERT_EQ(log.Messages().size(), 1u);
    EXPECT_EQ(log.Messages()[0].first, LogLevel::Info);
    EXPECT_EQ(log.Messages()[0].second, "2 devices");
}

TEST(LogTest, LogsWhatARunThrowsAndCarriesOn) {
    const test::CapturedLog log(LogLevel::Error);
    bool ran = false;

    RunLoggingExceptions("a task", [&ran] { ran = true; });
    RunLoggingExceptions("a broken task", [] { throw std::runtime_error("broken"); });
    RunLoggingExceptions("an odd task", [] { throw 7; });

    EXPECT_TRUE(ran);
    ASSERT_EQ(log.Messages().size(), 2u);
    EXPECT_EQ(log.Messages()[0].second, "a broken task threw: broken");
    EXPECT_EQ(log.Messages()[1].second, "an odd task threw a non-standard exception");
}

TEST(LogTest, DropsMessagesBelowTheLevel) {
    const test::CapturedLog log(LogLevel::Warning);
    EXPECT_EQ(GetLogLevel(), LogLevel::Warning);

    Log(LogLevel::Debug, "dropped");
    Log(LogLevel::Info, "dropped");
    Log(LogLevel::Warning, "kept");
    Log(LogLevel::Error, "kept");

    EXPECT_EQ(log.Messages().size(), 2u);
}

TEST(LogTest, OffIsALevelNotAMessage) {
    const test::CapturedLog everything(LogLevel::Debug);
    Log(LogLevel::Off, "dropped");

    SetLogLevel(LogLevel::Off);
    Log(LogLevel::Error, "dropped");

    EXPECT_TRUE(everything.Messages().empty());
}

TEST(LogTest, WritesPrefixedLinesToStderrWithoutASink) {
    const test::ScopedLogSettings settings(LogLevel::Debug, LogColor::Never);

    EXPECT_EQ(LogToStderr(LogLevel::Debug, "a"), "chrono_compute: debug: a\n");
    EXPECT_EQ(LogToStderr(LogLevel::Info, "b"), "chrono_compute: b\n");
    EXPECT_EQ(LogToStderr(LogLevel::Warning, "c"), "chrono_compute: warning: c\n");
    EXPECT_EQ(LogToStderr(LogLevel::Error, "d"), "chrono_compute: error: d\n");
}

TEST(LogTest, ColorsOnlyWarningAndErrorLabels) {
    const test::ScopedLogSettings settings(LogLevel::Debug, LogColor::Always);

    EXPECT_EQ(LogToStderr(LogLevel::Debug, "a"), "chrono_compute: debug: a\n");
    EXPECT_EQ(LogToStderr(LogLevel::Info, "b"), "chrono_compute: b\n");
    EXPECT_EQ(LogToStderr(LogLevel::Warning, "c"), "chrono_compute: \x1b[1;33mwarning: \x1b[0mc\n");
    EXPECT_EQ(LogToStderr(LogLevel::Error, "d"), "chrono_compute: \x1b[1;31merror: \x1b[0md\n");
}

TEST(LogTest, NeverColorsSinkMessages) {
    const test::ScopedLogSettings settings(LogLevel::Debug, LogColor::Always);
    const test::CapturedLog log(LogLevel::Debug);
    Log(LogLevel::Error, "plain");

    ASSERT_EQ(log.Messages().size(), 1u);
    EXPECT_EQ(log.Messages()[0].second, "plain");
}

class LogEnvironmentTest : public testing::Test {
  protected:
    void SetUp() override {
        GTEST_FLAG_SET(death_test_style, "threadsafe");
    }
};

TEST_F(LogEnvironmentTest, DefaultsToInfo) {
    const test::ScopedEnvironment unset("CHRONO_COMPUTE_LOG", std::nullopt);
    EXPECT_EXIT(std::exit(int(GetLogLevel())), testing::ExitedWithCode(int(LogLevel::Info)), "");
}

TEST_F(LogEnvironmentTest, ReadsTheLevelIgnoringCase) {
    const test::ScopedEnvironment error("CHRONO_COMPUTE_LOG", "Error");
    EXPECT_EXIT(std::exit(int(GetLogLevel())), testing::ExitedWithCode(int(LogLevel::Error)), "");
}

TEST_F(LogEnvironmentTest, WarnsAboutAnUnknownLevelAndUsesInfo) {
    const test::ScopedEnvironment loud("CHRONO_COMPUTE_LOG", "loud");
    EXPECT_EXIT(std::exit(int(GetLogLevel())), testing::ExitedWithCode(int(LogLevel::Info)),
                "chrono_compute: warning: CHRONO_COMPUTE_LOG is \"loud\"; it may be "
                "debug, info, warning, error or off");
}

TEST_F(LogEnvironmentTest, ReadsTheColorChoice) {
    const test::ScopedEnvironment always("CHRONO_COMPUTE_LOG_COLOR", "Always");
    EXPECT_EXIT(std::exit(int(GetLogColor())), testing::ExitedWithCode(int(LogColor::Always)), "");
}

TEST_F(LogEnvironmentTest, ColorsCapturedOutputOnlyWhenForced) {
    const test::ScopedEnvironment automatic("CHRONO_COMPUTE_LOG_COLOR", std::nullopt);
    const test::ScopedEnvironment noColorUnset("NO_COLOR", std::nullopt);
    const test::ScopedEnvironment forced("CLICOLOR_FORCE", "1");

    EXPECT_EXIT(
        {
            Log(LogLevel::Error, "x");
            std::exit(0);
        },
        testing::ExitedWithCode(0), "\x1b\\[1;31merror");

    const test::ScopedEnvironment noColor("NO_COLOR", "1");
    EXPECT_EXIT(
        {
            Log(LogLevel::Error, "x");
            std::exit(0);
        },
        testing::ExitedWithCode(0), "^chrono_compute: error: x");
}

} // namespace
} // namespace chrono_compute::util
