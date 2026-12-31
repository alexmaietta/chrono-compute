// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/IFence.h"

#include <algorithm>
#include <cmath>
#include <cstdlib>
#include <locale>
#include <optional>
#include <sstream>
#include <string>

#include "chrono_compute/runtime/core/Error.h"

namespace chrono_compute {

namespace {

using Seconds = std::chrono::duration<double>;

constexpr const char* stall_variable = "CHRONO_COMPUTE_GPU_STALL_SECONDS";

Seconds ReadStallLimit()
{
    constexpr Seconds default_limit(300.0);
    const char* text = std::getenv(stall_variable);
    if (!text || *text == '\0')
        return default_limit;

    std::istringstream stream(text);
    stream.imbue(std::locale::classic());
    double seconds = 0.0;
    stream >> seconds;
    const bool is_whole_text =
        !stream.fail() && stream.peek() == std::istringstream::traits_type::eof();
    if (!is_whole_text || !std::isfinite(seconds) || seconds < 0.0)
        throw ArgumentError(
            "{} must be a number of seconds, or 0 to wait forever, not {}", stall_variable, text
        );
    return Seconds(seconds);
}

}  // namespace

void IFence::Wait(uint64_t value) const
{
    Wait(value, [this] { return GetCompletedValue(); });
}

void IFence::Wait(uint64_t value, const ProgressMeasure& measure_progress) const
{
    using Clock = std::chrono::steady_clock;
    constexpr Seconds longest_slice(1.0);

    if (m_has_stalled)
        throw DeviceLostError("The device stopped finishing work in an earlier wait");

    const Seconds limit = ReadStallLimit();
    const bool is_limited = limit.count() > 0.0;
    const auto slice = std::chrono::duration_cast<std::chrono::nanoseconds>(
        is_limited ? std::min(limit, longest_slice) : longest_slice
    );

    std::optional<uint64_t> progress;
    Clock::time_point progressed = Clock::now();
    while (!WaitFor(value, slice))
    {
        const uint64_t reached = measure_progress();
        const Clock::time_point now = Clock::now();
        if (progress != reached)
        {
            progress = reached;
            progressed = now;
        }

        const bool is_stalled = is_limited && now - progressed >= limit;
        if (is_stalled)
        {
            m_has_stalled = true;
            throw DeviceLostError(
                "The device finished no work for {} seconds and counts as lost, set {} to wait "
                "longer",
                limit.count(),
                stall_variable
            );
        }
    }
}

}  // namespace chrono_compute
