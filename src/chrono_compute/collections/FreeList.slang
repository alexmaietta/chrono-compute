// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/collections/FreeListData.h"

namespace chrono_compute {

static const int free_list_no_index = -1;

int FreeListAcquire(uint64_t id)
{
    if (is_backward_pass)
        return free_list_no_index;

    Ptr<FreeListData> list = Ptr<FreeListData>(id);
    int free_count;
    InterlockedAdd(list->free_count, -1, free_count);
    if (free_count <= 0)
    {
        InterlockedAdd(list->free_count, 1);
        InterlockedAdd(list->failed_acquire_count, 1);
        return free_list_no_index;
    }
    return list->stack[free_count - 1];
}

bool FreeListRelease(uint64_t id, int index)
{
    if (is_backward_pass || index == free_list_no_index)
        return false;

    Ptr<FreeListData> list = Ptr<FreeListData>(id);
    bool is_inside = index >= 0 && index < list->capacity;
    if (!is_inside)
    {
        InterlockedAdd(list->failed_release_count, 1);
        return false;
    }

    int free_count;
    InterlockedAdd(list->free_count, 1, free_count);
    if (free_count >= list->capacity)
    {
        InterlockedAdd(list->free_count, -1);
        InterlockedAdd(list->failed_release_count, 1);
        return false;
    }
    list->stack[free_count] = index;
    return true;
}

}  // namespace chrono_compute
