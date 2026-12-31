# SPDX-License-Identifier: BSD-3-Clause
import os
import subprocess
import sys
from collections.abc import Iterator

import pytest

import chrono_compute as cc

SOURCE = """
[shader("compute")]
[numthreads(1, 1, 1)]
void Empty(uint3 thread: SV_DispatchThreadID)
{
}
"""


class RecordingLogger(cc.Logger):
    def __init__(self) -> None:
        super().__init__()
        self.messages: list[str] = []

    def debug(self, message: str) -> None:
        self.messages.append(f"debug {message}")

    def info(self, message: str) -> None:
        self.messages.append(f"info {message}")

    def warning(self, message: str) -> None:
        self.messages.append(f"warning {message}")

    def error(self, message: str) -> None:
        self.messages.append(f"error {message}")


@pytest.fixture
def logger() -> Iterator[RecordingLogger]:
    previous = cc.get_logger()
    recording = RecordingLogger()
    cc.set_logger(recording)
    yield recording
    cc.set_logger(previous)
    cc.set_log_level(cc.LOG_INFO)


def test_routes_module_loads_to_a_python_logger(logger: RecordingLogger) -> None:
    cc.Module(SOURCE, name="logged")

    assert cc.get_logger() is logger
    assert logger.messages[-1].startswith("info Module logged ")


def test_drops_messages_below_the_log_level(logger: RecordingLogger) -> None:
    cc.set_log_level(cc.LOG_WARNING)

    cc.Module(SOURCE, name="quiet")

    assert cc.get_log_level() == cc.LogLevel.WARNING
    assert logger.messages == []


def test_colors_every_level_but_info_in_a_terminal() -> None:
    if sys.platform == "win32":
        pytest.skip("needs a pseudo terminal")

    script = """
import chrono_compute as cc
logger = cc.get_logger()
logger.debug("detail")
logger.info("routine")
logger.warning("odd")
logger.error("broken")
"""
    environment = {name: value for name, value in os.environ.items() if name != "NO_COLOR"}
    reader, terminal = os.openpty()
    subprocess.run(
        [sys.executable, "-c", script],
        stdout=terminal,
        stderr=terminal,
        env=environment,
        check=True,
    )
    lines = os.read(reader, 4096).decode().splitlines()
    os.close(terminal)
    os.close(reader)

    blue, yellow, red, reset = "\033[34m", "\033[33m", "\033[31m", "\033[0m"
    assert lines == [
        f"{blue}detail{reset}",
        "routine",
        f"{yellow}chrono_compute Warning: odd{reset}",
        f"{red}chrono_compute Error: broken{reset}",
    ]
