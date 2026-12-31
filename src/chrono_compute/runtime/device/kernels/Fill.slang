// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/types/ArrayView.h"

[shader("compute")]
[numthreads(256, 1, 1)]
void FillComponents(uniform ArrayView<uint32_t> target,
                    uniform ArrayView<uint32_t> pattern,
                    uniform int thread_count,
                    uint3 thread: SV_DispatchThreadID)
{
    int first = int(thread.x);
    for (int index = first; index < target.shape[0]; index += thread_count)
        target[index] = pattern[index % pattern.shape[0]];
}

[shader("compute")]
[numthreads(256, 1, 1)]
void FillBytes(uniform ArrayView<uint8_t> target,
               uniform ArrayView<uint32_t> pattern,
               uniform int thread_count,
               uint3 thread: SV_DispatchThreadID)
{
    const int bytes_per_component = 4;
    const int bits_per_byte = 8;
    int pattern_size = bytes_per_component * pattern.shape[0];
    int first = int(thread.x);
    for (int index = first; index < target.shape[0]; index += thread_count)
    {
        int byte = index % pattern_size;
        uint32_t component = pattern[byte / bytes_per_component];
        int shift = bits_per_byte * (byte % bytes_per_component);
        target[index] = uint8_t(component >> shift);
    }
}
