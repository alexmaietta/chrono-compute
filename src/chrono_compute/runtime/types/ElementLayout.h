// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/types/Prelude.h"

#ifndef __SLANG__
#include <algorithm>
#include <cstddef>
#include <iterator>
#include <vector>
#endif

namespace chrono_compute {

static const int32_t element_layout_dimension_count = 4;

struct ElementLayout {
    uint64_t address;
    int32_t shape[element_layout_dimension_count];
    int32_t strides[element_layout_dimension_count];
};

#ifdef __SLANG__
uint64_t LocateElement(ElementLayout layout, int element)
{
    uint64_t address = layout.address;
    int remaining = element;
    for (int axis = element_layout_dimension_count - 1; axis >= 0; --axis)
    {
        bool is_last_index = remaining < layout.shape[axis];
        if (is_last_index)
            return address + uint64_t(int64_t(remaining) * layout.strides[axis]);

        int index = remaining % layout.shape[axis];
        remaining /= layout.shape[axis];
        address += uint64_t(int64_t(index) * layout.strides[axis]);
    }
    return address;
}
#else
inline ElementLayout DescribeElementLayout(
    uint64_t address,
    const std::vector<int32_t>& shape,
    const std::vector<int32_t>& strides
)
{
    const size_t padding = element_layout_dimension_count - shape.size();

    ElementLayout layout = {};
    layout.address = address;
    std::fill(std::begin(layout.shape), std::end(layout.shape), 1);
    std::copy(shape.begin(), shape.end(), layout.shape + padding);
    std::copy(strides.begin(), strides.end(), layout.strides + padding);
    return layout;
}
#endif

}  // namespace chrono_compute
