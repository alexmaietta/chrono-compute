// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/types/ArrayView.h"

namespace chrono_compute {

struct AppendLog {
    DevicePointer<uint32_t> items;
    DevicePointer<uint32_t> threads;
    int32_t first;
    int32_t capacity;
};

#ifdef __SLANG__
// clang-format off
struct AppendArrayView<T> {
    ArrayView<T> values;
    Ptr<int> count;
    Ptr<AppendLog> log;
};

#ifdef CHRONO_COMPUTE_DETERMINISTIC
static uint launch_thread;

void RecordItem<T>(AppendLog log, int slot, T item, int stride)
{
    int record = slot - log.first;
    if (record >= log.capacity)
        return;

    *Ptr<T>(uint64_t(log.items) + uint64_t(record) * uint64_t(stride)) = item;
    log.threads[record] = launch_thread;
}
#endif

void Append<T>(AppendArrayView<T> array, T item)
{
    if (is_backward_pass)
        return;

    int slot;
    InterlockedAdd(*array.count, 1, slot);
#ifdef CHRONO_COMPUTE_DETERMINISTIC
    RecordItem(*array.log, slot, item, array.values.strides[0]);
#else
    if (slot < Length(array.values))
        *array.values.Locate(slot) = item;
#endif
}
// clang-format on
#else
template <typename T>
struct AppendArrayView {
    ArrayView<T> values;
    DevicePointer<int32_t> count;
    DevicePointer<AppendLog> log;
};
#endif

}  // namespace chrono_compute
