# SPDX-License-Identifier: BSD-3-Clause
import pytest
from chrono_compute.utils import (
    NodeColoringAlgorithm,
    balance_node_colors,
    color_nodes,
    group_nodes_by_color,
)

import chrono_compute as cc

EDGES = [[0, 1], [1, 2], [2, 3], [3, 0], [0, 2]]


@pytest.mark.parametrize("algorithm", [NodeColoringAlgorithm.MCS, NodeColoringAlgorithm.GREEDY])
def test_colors_groups_and_balances(device: cc.Device, algorithm: NodeColoringAlgorithm) -> None:
    edges = cc.array(EDGES, dtype=cc.int32, device=device)
    colors = cc.zeros(8, dtype=cc.int32, device=device)

    color_count = color_nodes(edges, colors, algorithm)
    ratio = balance_node_colors(edges, colors, color_count, 1.5)
    groups = group_nodes_by_color(colors, color_count)

    listed = colors.list()
    assert color_count == 3
    assert all(listed[first] != listed[second] for first, second in EDGES)
    assert ratio == pytest.approx(1.5)
    assert sorted(node for group in groups for node in group.list()) == list(range(8))
