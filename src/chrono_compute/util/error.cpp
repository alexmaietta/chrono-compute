// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/util/error.h"

namespace chrono_compute::util {

Error::Error(const std::string& message) : std::runtime_error(message) {}

Error::~Error() = default;

UnsupportedError::~UnsupportedError() = default;

DeviceLostError::~DeviceLostError() = default;

OutOfMemoryError::~OutOfMemoryError() = default;

void ThrowUnimplemented(std::string_view what) {
    throw UnsupportedError(std::string(what) + " isn't implemented yet");
}

} // namespace chrono_compute::util
