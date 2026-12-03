// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstdlib>
#include <optional>
#include <string>
#include <string_view>
#include <utility>
#include <vector>

#include "chrono_compute/util/log.h"

namespace chrono_compute::test {

class ScopedEnvironment {
  public:
    ScopedEnvironment(const char* name, std::optional<std::string> value) : m_name(name) {
        if (const char* previous = std::getenv(name)) {
            m_previous = previous;
        }
        Set(value);
    }

    ~ScopedEnvironment() {
        Set(m_previous);
    }

    ScopedEnvironment(const ScopedEnvironment&) = delete;
    ScopedEnvironment& operator=(const ScopedEnvironment&) = delete;

  private:
    void Set(const std::optional<std::string>& value) const {
#ifdef _WIN32
        _putenv_s(m_name, value ? value->c_str() : "");
#else
        if (value) {
            setenv(m_name, value->c_str(), 1);
        } else {
            unsetenv(m_name);
        }
#endif
    }

    const char* m_name;
    std::optional<std::string> m_previous;
};

class ScopedLogSettings {
  public:
    explicit ScopedLogSettings(util::LogLevel level, util::LogColor color = util::GetLogColor())
        : m_level(util::GetLogLevel()), m_color(util::GetLogColor()) {
        util::SetLogLevel(level);
        util::SetLogColor(color);
    }

    ~ScopedLogSettings() {
        util::SetLogLevel(m_level);
        util::SetLogColor(m_color);
    }

    ScopedLogSettings(const ScopedLogSettings&) = delete;
    ScopedLogSettings& operator=(const ScopedLogSettings&) = delete;

  private:
    util::LogLevel m_level;
    util::LogColor m_color;
};

class CapturedLog {
  public:
    explicit CapturedLog(util::LogLevel level = util::LogLevel::Debug) : m_settings(level) {
        util::SetLogSink([this](util::LogLevel at, std::string_view message) {
            m_messages.emplace_back(at, std::string(message));
        });
    }

    ~CapturedLog() {
        util::SetLogSink(nullptr);
    }

    CapturedLog(const CapturedLog&) = delete;
    CapturedLog& operator=(const CapturedLog&) = delete;

    const std::vector<std::pair<util::LogLevel, std::string>>& Messages() const {
        return m_messages;
    }

  private:
    ScopedLogSettings m_settings;
    std::vector<std::pair<util::LogLevel, std::string>> m_messages;
};

}
