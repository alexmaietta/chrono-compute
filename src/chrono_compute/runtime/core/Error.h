// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <stdexcept>
#include <string_view>

#include "chrono_compute/runtime/core/Format.h"

#ifdef _MSC_VER
#define CHRONO_COMPUTE_EXCEPTION
#else
#define CHRONO_COMPUTE_EXCEPTION __attribute__((visibility("default")))
#endif

namespace chrono_compute {

class CHRONO_COMPUTE_EXCEPTION Error : public std::runtime_error {
  public:
    template <typename... Values>
    explicit Error(std::string_view format, const Values&... values)
        : std::runtime_error(FormatText(format, values...))
    {
    }
};

class CHRONO_COMPUTE_EXCEPTION ArgumentError : public Error {
  public:
    using Error::Error;
};

class CHRONO_COMPUTE_EXCEPTION IndexError : public Error {
  public:
    using Error::Error;
};

class CHRONO_COMPUTE_EXCEPTION UnsupportedError : public Error {
  public:
    using Error::Error;
};

class CHRONO_COMPUTE_EXCEPTION DriverError : public Error {
  public:
    using Error::Error;
};

class CHRONO_COMPUTE_EXCEPTION DeviceLostError : public DriverError {
  public:
    using DriverError::DriverError;
};

class CHRONO_COMPUTE_EXCEPTION OutOfMemoryError : public DriverError {
  public:
    using DriverError::DriverError;
};

}  // namespace chrono_compute
