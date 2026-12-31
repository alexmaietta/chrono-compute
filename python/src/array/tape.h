// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <optional>

#include "chrono_compute/runtime/array/tape/Tape.h"

namespace chrono_compute::python {

struct RecordableTape {
    explicit RecordableTape(bool check_overwrites)
        : tape(TapeOptions{check_overwrites})
    {
    }

    Tape tape;
    std::optional<ScopedTape> scope;
};

}  // namespace chrono_compute::python
