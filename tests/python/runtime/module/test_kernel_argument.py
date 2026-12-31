# SPDX-License-Identifier: BSD-3-Clause

import chrono_compute as cc


def test_lists_the_resources_its_structs_hold(device):
    held = cc.zeros(2, dtype=cc.float32, device=device)
    texture = cc.Texture2D(cc.zeros((1, 1), dtype=cc.float32, device=device))
    views = cc.zeros(1, dtype=cc.uint64, device=device)

    argument = cc.KernelArgument(views, resources=[held, texture])

    assert argument.resources[0].ptr == held.ptr
    assert len(argument.resources) == 2
    assert len(argument.textures) == 1
