// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <memory>
#include <string>
#include <vector>

#include "chrono_compute/runtime/core/Logger.h"

namespace chrono_compute {

class LogRecording {
  public:
    LogRecording()
    {
        SetLogger(m_logger);
    }

    ~LogRecording()
    {
        SetLogger(m_previous);
    }

    LogRecording(const LogRecording&) = delete;
    LogRecording& operator=(const LogRecording&) = delete;

    const std::vector<std::string>& GetMessages() const
    {
        return m_logger->messages;
    }

  private:
    class RecordingLogger : public Logger {
      public:
        void Debug(const std::string& message) override
        {
            messages.push_back(message);
        }

        void Info(const std::string& message) override
        {
            messages.push_back(message);
        }

        void Warning(const std::string& message) override
        {
            messages.push_back(message);
        }

        void Error(const std::string& message) override
        {
            messages.push_back(message);
        }

        std::vector<std::string> messages;
    };

    std::shared_ptr<Logger> m_previous = GetLogger();
    std::shared_ptr<RecordingLogger> m_logger = std::make_shared<RecordingLogger>();
};

}  // namespace chrono_compute
