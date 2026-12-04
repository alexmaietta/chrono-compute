// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/util/log.h"

#include <atomic>
#include <cstdio>
#include <exception>
#include <iterator>
#include <mutex>
#include <string>
#include <utility>

#if defined(_WIN32)
#include <io.h>
#include <windows.h>
#else
#include <unistd.h>
#endif

#include <fmt/format.h>

#include "chrono_compute/util/environment.h"
#include "chrono_compute/util/error.h"

namespace chrono_compute::util {
namespace {

constexpr Choice<LogLevel> kLevels[] = {{"debug", LogLevel::Debug},
                                        {"info", LogLevel::Info},
                                        {"warning", LogLevel::Warning},
                                        {"error", LogLevel::Error},
                                        {"off", LogLevel::Off}};

constexpr Choice<LogColor> kColors[] = {
    {"auto", LogColor::Auto}, {"always", LogColor::Always}, {"never", LogColor::Never}};

struct LevelStyle {
    const char* label;
    const char* color;
};

constexpr LevelStyle kLevelStyles[] = {
    {"debug: ", ""}, {"", ""}, {"warning: ", "\x1b[1;33m"}, {"error: ", "\x1b[1;31m"}};

static_assert(std::size(kLevelStyles) == size_t(LogLevel::Off));

constexpr const char* kResetColor = "\x1b[0m";

template <class Value, size_t Count>
Value ReadChoiceOrWarn(const char* name, const Choice<Value> (&choices)[Count], Value fallback) {
    try {
        return ReadEnvironmentChoice(name, choices).value_or(fallback);
    } catch (const Error& error) {
        std::fprintf(stderr, "chrono_compute: warning: %s\n", error.what());
        return fallback;
    }
}

bool IsStderrTerminal() {
#if defined(_WIN32)
    if (!_isatty(_fileno(stderr))) {
        return false;
    }
    const HANDLE handle = GetStdHandle(STD_ERROR_HANDLE);
    DWORD mode = 0;
    return handle != INVALID_HANDLE_VALUE && GetConsoleMode(handle, &mode) &&
           SetConsoleMode(handle, mode | ENABLE_VIRTUAL_TERMINAL_PROCESSING);
#else
    return isatty(fileno(stderr)) != 0;
#endif
}

bool TerminalWantsColor() {
    if (!ReadEnvironmentVariable("NO_COLOR").empty()) {
        return false;
    }

    const std::string forced = ReadEnvironmentVariable("CLICOLOR_FORCE");
    if (!forced.empty() && forced != "0") {
        return true;
    }

    return ReadEnvironmentVariable("TERM") != "dumb" && IsStderrTerminal();
}

struct LogState {
    std::atomic<LogLevel> level{ReadChoiceOrWarn("CHRONO_COMPUTE_LOG", kLevels, LogLevel::Info)};
    std::atomic<LogColor> color{
        ReadChoiceOrWarn("CHRONO_COMPUTE_LOG_COLOR", kColors, LogColor::Auto)};
    bool terminalWantsColor = TerminalWantsColor();
    std::mutex mutex;
    LogSink sink;
};

LogState& State() {
    static LogState state;
    return state;
}

bool ShouldColor(const LogState& state) {
    const LogColor color = state.color.load(std::memory_order_relaxed);
    if (color == LogColor::Auto) {
        return state.terminalWantsColor;
    }
    return color == LogColor::Always;
}

} // namespace

LogLevel GetLogLevel() {
    return State().level.load(std::memory_order_relaxed);
}

void SetLogLevel(LogLevel level) {
    State().level.store(level, std::memory_order_relaxed);
}

LogColor GetLogColor() {
    return State().color.load(std::memory_order_relaxed);
}

void SetLogColor(LogColor color) {
    State().color.store(color, std::memory_order_relaxed);
}

void SetLogSink(LogSink sink) {
    LogState& state = State();
    const std::lock_guard<std::mutex> lock(state.mutex);
    state.sink = std::move(sink);
}

void Log(LogLevel level, std::string_view message) {
    if (level == LogLevel::Off || level < GetLogLevel()) {
        return;
    }

    LogState& state = State();
    const std::lock_guard<std::mutex> lock(state.mutex);
    if (state.sink) {
        state.sink(level, message);
        return;
    }

    const LevelStyle& style = kLevelStyles[size_t(level)];
    const bool colored = ShouldColor(state) && *style.color != '\0';
    std::fprintf(stderr, "chrono_compute: %s%s%s%.*s\n", colored ? style.color : "", style.label,
                 colored ? kResetColor : "", int(message.size()), message.data());
}

void RunLoggingExceptions(std::string_view task, const std::function<void()>& run) {
    try {
        run();
    } catch (const std::exception& error) {
        Log(LogLevel::Error, fmt::format("{} threw: {}", task, error.what()));
    } catch (...) {
        Log(LogLevel::Error, fmt::format("{} threw a non-standard exception", task));
    }
}

} // namespace chrono_compute::util
