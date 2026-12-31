# SPDX-License-Identifier: BSD-3-Clause
import numpy as np

import chrono_compute as cc

CLAIM = """
#include "chrono_compute/collections/FreeList.slang"
#include "chrono_compute/collections/HashMap.slang"
#include "chrono_compute/runtime/types/ArrayView.h"

[shader("compute")]
[numthreads(1, 1, 1)]
void Claim(uniform uint64_t map, uniform uint64_t pool, uniform ArrayView<uint64_t> keys, uint3 thread: SV_DispatchThreadID)
{
    HashMapEntry entry = HashMapInsert(map, keys[int(thread.x)], -1);
    if (entry.is_new)
        HashMapSetValue(map, entry.index, FreeListAcquire(pool));
}
"""


def test_claims_pool_slots_for_keys_from_a_runtime_kernel(device: cc.Device) -> None:
    keys = cc.array(np.array([5, 9, 5, 1 << 40], dtype=np.uint64), device=device)
    tiles = cc.HashMap(8, device=device)
    pool = cc.FreeList(8, device=device)

    cc.launch(cc.Module(CLAIM).get_kernel("Claim"), 4, inputs=[tiles.id, pool.id, keys])

    slots = cc.zeros(4, dtype=cc.int32, device=device)
    tiles.find(keys, slots)
    assert sorted(set(slots.list())) == [0, 1, 2]
    assert tiles.get_count() == 3
    assert pool.get_used_count() == 3


def test_erases_keys_up_to_a_count_on_the_device(device: cc.Device) -> None:
    keys = cc.array(np.arange(4, dtype=np.uint64), device=device)
    tiles = cc.HashMap(4, device=device)
    tiles.insert(keys, cc.array([10, 11, 12, 13], dtype=cc.int32, device=device))

    tiles.erase(keys, key_count=cc.array([2], dtype=cc.int32, device=device))

    found = cc.zeros(4, dtype=cc.int32, device=device)
    tiles.find(keys, found, missing_value=-5)
    assert found.list() == [-5, -5, 12, 13]


def test_grows_a_free_list(device: cc.Device) -> None:
    pool = cc.FreeList(2, device=device)
    indices = cc.zeros(3, dtype=cc.int32, device=device)
    pool.acquire(indices)

    assert pool.get_failed_acquire_count() == 1
    assert pool.grow()
    pool.release(indices)
    assert pool.capacity == 3
    assert pool.get_free_count() == 3
