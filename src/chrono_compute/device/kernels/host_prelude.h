// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include "chrono_compute/device/kernels/host_atomics.h"
#include "chrono_compute/device/kernels/host_runtime.h"
#include "chrono_compute/device/programs/entry_point.h"
#include "slang-cpp-prelude.h"

#undef SLANG_PRELUDE_EXPORT
#define SLANG_PRELUDE_EXPORT

namespace chrono_compute::device {

using HostGroupsEntry = void (*)(::ComputeVaryingInput* input, void* params, void* globals);

using HostThreadEntry = void (*)(::ComputeThreadVaryingInput* input, void* params, void* globals);

template <HostGroupsEntry Entry> void RunHostGroups(const GroupRange& groups, void* params) {
    ::ComputeVaryingInput input = {{groups.begin.x, groups.begin.y, groups.begin.z},
                                   {groups.end.x, groups.end.y, groups.end.z}};
    Entry(&input, params, nullptr);
}

template <HostThreadEntry Entry> void RunHostThread(const ThreadIndex& thread, void* params) {
    ::ComputeThreadVaryingInput input = {{thread.group.x, thread.group.y, thread.group.z},
                                         {thread.thread.x, thread.thread.y, thread.thread.z}};
    Entry(&input, params, nullptr);
}

} // namespace chrono_compute::device
