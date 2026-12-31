// SPDX-License-Identifier: BSD-3-Clause

#include <memory>
#include <string>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/core/Logger.h"

using namespace chrono_compute;

namespace {

class RecordingLogger : public Logger {
  public:
    void Debug(const std::string& message) override
    {
        messages.push_back("debug " + message);
    }

    void Info(const std::string& message) override
    {
        messages.push_back("info " + message);
    }

    void Warning(const std::string& message) override
    {
        messages.push_back("warning " + message);
    }

    void Error(const std::string& message) override
    {
        messages.push_back("error " + message);
    }

    std::vector<std::string> messages;
};

class CORE_logger : public ::testing::Test {
  protected:
    void SetUp() override
    {
        SetLogger(m_logger);
    }

    void TearDown() override
    {
        SetLogger(nullptr);
        SetLogLevel(LogLevel::Info);
    }

    std::shared_ptr<RecordingLogger> m_logger = std::make_shared<RecordingLogger>();
};

}  // namespace

TEST_F(CORE_logger, sends_each_level_to_the_logger)
{
    SetLogLevel(LogLevel::Debug);

    LogDebug("Module {} load", "__main__");
    LogInfo("took {} ms", 2);
    LogWarning("slow");
    LogError("failed");

    EXPECT_EQ(
        m_logger->messages,
        (std::vector<std::string>{
            "debug Module __main__ load", "info took 2 ms", "warning slow", "error failed"
        })
    );
}

TEST_F(CORE_logger, drops_messages_below_the_log_level)
{
    SetLogLevel(LogLevel::Warning);

    LogDebug("hidden");
    LogInfo("hidden");
    LogWarning("shown");

    EXPECT_EQ(m_logger->messages, std::vector<std::string>{"warning shown"});
}

TEST_F(CORE_logger, restores_the_console_logger)
{
    SetLogger(nullptr);

    EXPECT_NE(GetLogger(), nullptr);
    EXPECT_NE(GetLogger(), m_logger);
}

TEST_F(CORE_logger, writes_plain_lines_when_output_is_not_a_terminal)
{
    SetLogger(nullptr);

    ::testing::internal::CaptureStdout();
    LogInfo("Device '{}' creation took {}", "vulkan:0", "1.00 ms");

    EXPECT_EQ(
        ::testing::internal::GetCapturedStdout(), "Device 'vulkan:0' creation took 1.00 ms\n"
    );
}
