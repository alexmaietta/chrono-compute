// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <stdexcept>
#include <string_view>

#include "chrono_compute/runtime/core/Format.h"

namespace chrono_compute {

class Error : public std::runtime_error {
  public:
    template <typename... Values>
    explicit Error(std::string_view format, const Values&... values)
        : std::runtime_error(FormatText(format, values...))
    {
    }
};

class ArgumentError : public Error {
  public:
    using Error::Error;
};

class IndexError : public Error {
  public:
    using Error::Error;
};

class UnsupportedError : public Error {
  public:
    using Error::Error;
};

class DriverError : public Error {
  public:
    using Error::Error;
};

class DeviceLostError : public DriverError {
  public:
    using DriverError::DriverError;
};

class OutOfMemoryError : public DriverError {
  public:
    using DriverError::DriverError;
};

}  // namespace chrono_compute
