// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <stdexcept>
#include <string>
#include <string_view>

#include "chrono_compute/util_export.h"

namespace chrono_compute::util {

class CHRONO_COMPUTE_UTIL_API Error : public std::runtime_error {
  public:
    explicit Error(const std::string& message);
    ~Error() override;
};

class CHRONO_COMPUTE_UTIL_API UnsupportedError : public Error {
  public:
    using Error::Error;
    ~UnsupportedError() override;
};

class CHRONO_COMPUTE_UTIL_API DeviceLostError : public Error {
  public:
    using Error::Error;
    ~DeviceLostError() override;
};

class CHRONO_COMPUTE_UTIL_API OutOfMemoryError : public Error {
  public:
    using Error::Error;
    ~OutOfMemoryError() override;
};

[[noreturn]] CHRONO_COMPUTE_UTIL_API void ThrowUnimplemented(std::string_view what);

} // namespace chrono_compute::util
