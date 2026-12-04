// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <string>

#include "chrono_compute/util/error.h"

namespace chrono_compute::test {

template <class Run> std::string CatchError(Run run) {
    try {
        run();
    } catch (const util::Error& error) {
        return error.what();
    }
    return "nothing was thrown";
}

} // namespace chrono_compute::test
