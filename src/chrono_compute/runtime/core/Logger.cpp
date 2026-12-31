// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/core/Logger.h"

#include <atomic>
#include <cstdio>
#include <cstdlib>
#include <iostream>
#include <mutex>
#include <utility>

#if defined(_WIN32)
#include <io.h>
#else
#include <unistd.h>
#endif

namespace chrono_compute {

namespace {

bool IsTerminal(FILE* file)
{
#if defined(_WIN32)
    return _isatty(_fileno(file)) != 0;
#else
    return isatty(fileno(file)) != 0;
#endif
}

class ConsoleLogger : public Logger {
  public:
    void Debug(const std::string& message) override
    {
        constexpr std::string_view blue = "\033[34m";
        WriteLine(std::cout, stdout, blue, message);
    }

    void Info(const std::string& message) override
    {
        constexpr std::string_view terminal_default = "";
        WriteLine(std::cout, stdout, terminal_default, message);
    }

    void Warning(const std::string& message) override
    {
        constexpr std::string_view yellow = "\033[33m";
        WriteLine(std::cerr, stderr, yellow, "chrono_compute Warning: " + message);
    }

    void Error(const std::string& message) override
    {
        constexpr std::string_view red = "\033[31m";
        WriteLine(std::cerr, stderr, red, "chrono_compute Error: " + message);
    }

  private:
    void WriteLine(
        std::ostream& stream,
        FILE* file,
        std::string_view color,
        const std::string& message
    )
    {
        constexpr std::string_view reset = "\033[0m";
        const bool uses_color = !color.empty() && IsTerminal(file) && !std::getenv("NO_COLOR");

        const std::lock_guard<std::mutex> lock(m_mutex);
        if (uses_color)
            stream << color << message << reset << '\n';
        else
            stream << message << '\n';
        stream.flush();
    }

    std::mutex m_mutex;
};

struct LoggerState {
    std::mutex mutex;
    std::shared_ptr<Logger> logger = std::make_shared<ConsoleLogger>();
    std::atomic<LogLevel> level = LogLevel::Info;
};

LoggerState& GetLoggerState()
{
    static LoggerState state;
    return state;
}

thread_local LogDeferral* t_deferral = nullptr;

}  // namespace

std::shared_ptr<Logger> GetLogger()
{
    LoggerState& state = GetLoggerState();
    const std::lock_guard<std::mutex> lock(state.mutex);
    return state.logger;
}

void SetLogger(std::shared_ptr<Logger> logger)
{
    std::shared_ptr<Logger> active = logger ? std::move(logger) : std::make_shared<ConsoleLogger>();

    LoggerState& state = GetLoggerState();
    const std::lock_guard<std::mutex> lock(state.mutex);
    state.logger.swap(active);
}

LogLevel GetLogLevel()
{
    return GetLoggerState().level;
}

void SetLogLevel(LogLevel level)
{
    GetLoggerState().level = level;
}

void Log(const LogMessage& message)
{
    if (t_deferral)
    {
        t_deferral->Add(message);
        return;
    }

    const std::shared_ptr<Logger> logger = GetLogger();
    switch (message.level)
    {
    case LogLevel::Debug:
        return logger->Debug(message.text);
    case LogLevel::Info:
        return logger->Info(message.text);
    case LogLevel::Warning:
        return logger->Warning(message.text);
    case LogLevel::Error:
        return logger->Error(message.text);
    }
}

LogDeferral::LogDeferral()
    : m_previous(std::exchange(t_deferral, this))
{
}

LogDeferral::~LogDeferral()
{
    t_deferral = m_previous;
}

void LogDeferral::Add(const LogMessage& message)
{
    m_messages.push_back(message);
}

std::vector<LogMessage> LogDeferral::TakeMessages()
{
    return std::exchange(m_messages, {});
}

}  // namespace chrono_compute
