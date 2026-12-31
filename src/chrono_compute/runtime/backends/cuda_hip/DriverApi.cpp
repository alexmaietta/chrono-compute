// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/cuda_hip/DriverApi.h"

#include <algorithm>
#include <array>

#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/core/Logger.h"

namespace chrono_compute {

namespace {

bool IsDeviceLost(int code)
{
    constexpr std::array<int, 11> lost_codes = {214, 700, 702, 709, 710, 714,
                                                715, 716, 717, 718, 719};
    return std::find(lost_codes.begin(), lost_codes.end(), code) != lost_codes.end();
}

}  // namespace

void DriverApi::Check(int code, const char* call) const
{
    constexpr int out_of_memory = 2;
    if (code == out_of_memory)
        throw OutOfMemoryError("{} failed, {}", call, DescribeError(code));
    if (IsDeviceLost(code))
        throw DeviceLostError("{} failed, {}", call, DescribeError(code));
    if (code != 0)
        throw DriverError("{} failed, {}", call, DescribeError(code));
}

void DriverApi::Warn(int code, const char* call, const std::string& alias) const noexcept
{
    constexpr int shut_down = 4;
    if (code != 0 && code != shut_down)
        LogWarning("{} failed on device '{}', {}", call, alias, DescribeError(code));
}

std::string DriverApi::DescribeError(int code) const
{
    const char* text = nullptr;
    const int result = get_error_text.call(code, &text);
    if (result != 0 || !text)
        return "error " + std::to_string(code);
    return text;
}

}  // namespace chrono_compute
