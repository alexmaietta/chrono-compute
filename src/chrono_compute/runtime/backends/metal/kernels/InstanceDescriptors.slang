// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/metal/kernels/InstanceDescriptors.h"
#include "chrono_compute/runtime/types/DevicePointer.h"

using namespace chrono_compute::metal;

static const int row_count = 3;
static const int column_count = 4;
static const uint low_bits = 24;
static const uint low_mask = (1u << low_bits) - 1u;

[shader("compute")]
[numthreads(64, 1, 1)]
void WriteInstanceDescriptors(uniform DevicePointer<InstanceRecord> records,
                              uniform DevicePointer<InstanceDescriptor> descriptors,
                              uniform uint32_t instance_count,
                              uint3 thread: SV_DispatchThreadID)
{
    uint index = thread.x;
    if (index >= instance_count)
        return;

    InstanceRecord record = records[index];
    InstanceDescriptor descriptor;
    for (int column = 0; column < column_count; ++column)
        for (int row = 0; row < row_count; ++row)
            descriptor.transform[column * row_count + row] = record.transform[row * column_count + column];

    bool has_structure = record.bottom_level != 0;
    descriptor.options = record.table_offset_and_flags >> low_bits;
    descriptor.mask = has_structure ? record.custom_index_and_mask >> low_bits : 0;
    descriptor.table_offset = record.table_offset_and_flags & low_mask;
    descriptor.custom_index = record.custom_index_and_mask & low_mask;
    descriptor.bottom_level = has_structure ? *(uint64_t*)record.bottom_level : 0;
    descriptors[index] = descriptor;
}
