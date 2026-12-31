// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <memory>
#include <string>
#include <utility>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/core/Logger.h"

namespace chrono_compute {

class FailingLogger : public Logger {
  public:
    explicit FailingLogger(std::shared_ptr<Logger> console)
        : m_console(std::move(console))
    {
    }

    void Debug(const std::string& message) override
    {
        m_console->Debug(message);
    }

    void Info(const std::string& message) override
    {
        m_console->Info(message);
    }

    void Warning(const std::string& message) override
    {
        m_console->Warning(message);
    }

    void Error(const std::string& message) override
    {
        ADD_FAILURE() << "chrono_compute logged an error: " << message;
    }

  private:
    std::shared_ptr<Logger> m_console;
};

class ErrorLogFailure : public ::testing::Environment {
  public:
    void SetUp() override
    {
        SetLogger(std::make_shared<FailingLogger>(GetLogger()));
    }

    void TearDown() override
    {
        SetLogger(nullptr);
    }
};

inline ::testing::Environment* const error_log_failure =
    ::testing::AddGlobalTestEnvironment(new ErrorLogFailure);

}  // namespace chrono_compute
