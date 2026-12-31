// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/device/kernels/StridedCopy.h"

void CopyUnits<T>(StridedCopy copy, int unit_size, uint thread)
{
    int unit_count = copy.element_size / unit_size;
    for (int element = int(thread); element < copy.element_count; element += copy.thread_count)
    {
        Ptr<T> target = Ptr<T>(LocateElement(copy.target, element));
        Ptr<T> source = Ptr<T>(LocateElement(copy.source, element));
        for (int unit = 0; unit < unit_count; ++unit)
            target[unit] = source[unit];
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void CopyElementWords(uniform StridedCopy copy, uint3 thread: SV_DispatchThreadID)
{
    const int bytes_per_word = 4;
    CopyUnits<uint>(copy, bytes_per_word, thread.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void CopyElementBytes(uniform StridedCopy copy, uint3 thread: SV_DispatchThreadID)
{
    CopyUnits<uint8_t>(copy, 1, thread.x);
}

void CopyIndexedUnits<T>(IndexedCopy copy, uint thread)
{
    int unit_count = copy.element_size / int(sizeof(T));
    for (int element = int(thread); element < copy.element_count; element += copy.thread_count)
    {
        Ptr<T> target = Ptr<T>(LocateIndexedElement(copy.target, element));
        Ptr<T> source = Ptr<T>(LocateIndexedElement(copy.source, element));
        for (int unit = 0; unit < unit_count; ++unit)
            target[unit] = source[unit];
    }
}

[shader("compute")]
[numthreads(256, 1, 1)]
void CopyIndexedWords(uniform IndexedCopy copy, uint3 thread: SV_DispatchThreadID)
{
    CopyIndexedUnits<uint>(copy, thread.x);
}

[shader("compute")]
[numthreads(256, 1, 1)]
void CopyIndexedBytes(uniform IndexedCopy copy, uint3 thread: SV_DispatchThreadID)
{
    CopyIndexedUnits<uint8_t>(copy, thread.x);
}
