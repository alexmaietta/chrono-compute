# SPDX-License-Identifier: BSD-3-Clause
import pytest

import chrono_compute as cc


@pytest.fixture(params=[cc.TextureMode.HARDWARE, cc.TextureMode.SOFTWARE])
def mode(device: cc.Device, request: pytest.FixtureRequest) -> cc.TextureMode:
    chosen: cc.TextureMode = request.param
    if chosen == cc.TextureMode.HARDWARE and not device.supports_hardware_textures:
        pytest.skip("needs hardware textures")
    return chosen
