// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/types/ElementLayout.h"

namespace chrono_compute {

struct StridedCopy {
    ElementLayout target;
    ElementLayout source;
    int32_t element_size;
    int32_t element_count;
    int32_t thread_count;
};

struct IndexedLayout {
    ElementLayout elements;
    uint64_t lookups[element_layout_dimension_count];
};

struct IndexedCopy {
    IndexedLayout target;
    IndexedLayout source;
    int32_t element_size;
    int32_t element_count;
    int32_t thread_count;
};

#ifdef __SLANG__
uint64_t LocateIndexedElement(IndexedLayout layout, int element)
{
    uint64_t address = layout.elements.address;
    int remaining = element;
    for (int axis = element_layout_dimension_count - 1; axis >= 0; --axis)
    {
        int index = remaining % layout.elements.shape[axis];
        remaining /= layout.elements.shape[axis];
        int position = Ptr<int>(layout.lookups[axis])[index];
        address += uint64_t(int64_t(position) * layout.elements.strides[axis]);
    }
    return address;
}
#else
inline bool IsWordAligned(
    const ElementLayout& target,
    const ElementLayout& source,
    int32_t element_size
)
{
    static constexpr int64_t word_size = sizeof(uint32_t);
    const auto is_multiple = [](int64_t value) { return value % word_size == 0; };

    bool is_aligned = is_multiple(element_size) &&
                      is_multiple(static_cast<int64_t>(target.address)) &&
                      is_multiple(static_cast<int64_t>(source.address));
    for (int axis = 0; axis < element_layout_dimension_count; ++axis)
        is_aligned =
            is_aligned && is_multiple(target.strides[axis]) && is_multiple(source.strides[axis]);
    return is_aligned;
}
#endif

}  // namespace chrono_compute
