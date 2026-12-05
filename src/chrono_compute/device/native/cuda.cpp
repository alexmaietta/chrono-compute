// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/device/native/cuda.h"

#include "chrono_compute/util/error.h"

namespace chrono_compute::device::cuda {

uint64_t GetContext(const Device&) {
    util::ThrowUnimplemented("cuda::GetContext");
}

uint64_t GetStream(BackendRecording&) {
    util::ThrowUnimplemented("cuda::GetStream");
}

} // namespace chrono_compute::device::cuda
