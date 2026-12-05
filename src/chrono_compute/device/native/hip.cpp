// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/native/hip.h"

#include "chrono_compute/util/error.h"

namespace chrono_compute::device::hip {

uint64_t GetContext(const Device&) {
    util::ThrowUnimplemented("hip::GetContext");
}

uint64_t GetStream(BackendRecording&) {
    util::ThrowUnimplemented("hip::GetStream");
}

} // namespace chrono_compute::device::hip
