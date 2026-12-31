// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <memory>
#include <string>
#include <string_view>
#include <vector>

#include "chrono_compute/runtime/core/Format.h"

namespace chrono_compute {

enum class LogLevel {
    Debug = 10,
    Info = 20,
    Warning = 30,
    Error = 40,
};

class Logger {
  public:
    virtual ~Logger() = default;

    virtual void Debug(const std::string& message) = 0;
    virtual void Info(const std::string& message) = 0;
    virtual void Warning(const std::string& message) = 0;
    virtual void Error(const std::string& message) = 0;
};

std::shared_ptr<Logger> GetLogger();
void SetLogger(std::shared_ptr<Logger> logger);

LogLevel GetLogLevel();
void SetLogLevel(LogLevel level);

struct LogMessage {
    LogLevel level;
    std::string text;
};

void Log(const LogMessage& message);

class LogDeferral {
  public:
    LogDeferral();
    ~LogDeferral();

    LogDeferral(const LogDeferral&) = delete;
    LogDeferral& operator=(const LogDeferral&) = delete;

    void Add(const LogMessage& message);
    std::vector<LogMessage> TakeMessages();

  private:
    LogDeferral* m_previous;
    std::vector<LogMessage> m_messages;
};

template <typename... Values>
void LogDebug(std::string_view format, const Values&... values)
{
    if (GetLogLevel() <= LogLevel::Debug)
        Log({LogLevel::Debug, FormatText(format, values...)});
}

template <typename... Values>
void LogInfo(std::string_view format, const Values&... values)
{
    if (GetLogLevel() <= LogLevel::Info)
        Log({LogLevel::Info, FormatText(format, values...)});
}

template <typename... Values>
void LogWarning(std::string_view format, const Values&... values)
{
    if (GetLogLevel() <= LogLevel::Warning)
        Log({LogLevel::Warning, FormatText(format, values...)});
}

template <typename... Values>
void LogError(std::string_view format, const Values&... values)
{
    Log({LogLevel::Error, FormatText(format, values...)});
}

}  // namespace chrono_compute
