// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <chrono>
#include <iomanip>
#include <sstream>
#include <string>

namespace chrono_compute {

class Stopwatch {
  public:
    std::string FormatElapsed() const
    {
        const std::chrono::duration<double, std::milli> elapsed = Clock::now() - m_start;
        std::ostringstream text;
        text << std::fixed << std::setprecision(2) << elapsed.count() << " ms";
        return text.str();
    }

  private:
    using Clock = std::chrono::steady_clock;

    Clock::time_point m_start = Clock::now();
};

}  // namespace chrono_compute
