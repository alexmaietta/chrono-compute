// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/types/Prelude.h"

namespace chrono_compute {

#ifdef __SLANG__
typealias DevicePointer<T> = Ptr<T>;
#else
template <typename T>
struct DevicePointer {
    uint64_t address;
};
#endif

}  // namespace chrono_compute
