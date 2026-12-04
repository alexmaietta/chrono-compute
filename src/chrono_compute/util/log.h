// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <functional>
#include <string_view>

#include "chrono_compute/util_export.h"

namespace chrono_compute::util {

enum class LogLevel : int { Debug, Info, Warning, Error, Off };

enum class LogColor : int { Auto, Always, Never };

using LogSink = std::function<void(LogLevel level, std::string_view message)>;

CHRONO_COMPUTE_UTIL_API LogColor GetLogColor();

CHRONO_COMPUTE_UTIL_API void SetLogColor(LogColor color);

CHRONO_COMPUTE_UTIL_API LogLevel GetLogLevel();

CHRONO_COMPUTE_UTIL_API void SetLogLevel(LogLevel level);

CHRONO_COMPUTE_UTIL_API void SetLogSink(LogSink sink);

CHRONO_COMPUTE_UTIL_API void Log(LogLevel level, std::string_view message);

CHRONO_COMPUTE_UTIL_API void RunLoggingExceptions(std::string_view task,
                                                  const std::function<void()>& run);

} // namespace chrono_compute::util
