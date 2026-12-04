// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstdint>

#include "chrono_compute/device/programs/entry_point.h"

namespace chrono_compute::device::backends::cpu {

constexpr uint64_t kMaxCooperativeLanes = 1024;

struct CooperativeKernel {
    void (*runThread)(const ThreadIndex& thread, void* params) = nullptr;
    void* params = nullptr;
    Size3 groupSize;
};

void RunCooperativeGroups(const CooperativeKernel& kernel, const GroupRange& groups);

} // namespace chrono_compute::device::backends::cpu
