// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/native/metal.h"

#include "chrono_compute/util/error.h"

namespace chrono_compute::device::metal {

DeviceHandles GetHandles(const Device&) {
    util::ThrowUnimplemented("metal::GetHandles");
}

uint64_t GetEncoder(BackendRecording&) {
    util::ThrowUnimplemented("metal::GetEncoder");
}

} // namespace chrono_compute::device::metal
