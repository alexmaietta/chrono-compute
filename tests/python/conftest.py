# SPDX-License-Identifier: BSD-3-Clause
import itertools
import os
from collections.abc import Iterator

import pytest

import chrono_compute as cc

domain_numbers = itertools.count()


class FailingLogger(cc.Logger):
    def __init__(self, console: cc.Logger) -> None:
        super().__init__()
        self.console = console
        self.errors: list[str] = []

    def debug(self, message: str) -> None:
        self.console.debug(message)

    def info(self, message: str) -> None:
        self.console.info(message)

    def warning(self, message: str) -> None:
        self.console.warning(message)

    def error(self, message: str) -> None:
        self.errors.append(message)


@pytest.fixture(autouse=True)
def logged_errors() -> Iterator[list[str]]:
    console = cc.get_logger()
    logger = FailingLogger(console)
    cc.set_logger(logger)
    yield logger.errors
    cc.set_logger(console)
    assert logger.errors == []


@pytest.fixture(scope="session", autouse=True)
def device() -> Iterator[cc.Device]:
    alias = os.environ.get("CHRONO_COMPUTE_TEST_DEVICE")
    with cc.ScopedDevice(cc.Device(alias) if alias else cc.get_device()):
        yield cc.get_device()


@pytest.fixture
def cuda_device(device: cc.Device) -> cc.Device:
    if cc.cuda.find_ordinal(device) is None:
        pytest.skip("needs a device CUDA or HIP can use")
    return device


@pytest.fixture
def dlpack_device(device: cc.Device, request: pytest.FixtureRequest) -> cc.Device:
    if device.backend_kind != cc.BackendKind.CPU:
        request.getfixturevalue("cuda_device")
    return device


@pytest.fixture
def driver_device(cuda_device: cc.Device) -> cc.Device:
    driver = "hip" if cc.cuda.find_driver(cuda_device) == cc.BackendKind.HIP else "cuda"
    return cc.get_device(f"{driver}:{cc.cuda.find_ordinal(cuda_device)}")


@pytest.fixture
def recording() -> Iterator[cc.ProfileDomain]:
    domain = cc.ProfileDomain(f"python test domain {next(domain_numbers)}")
    cc.set_profiling(True)
    cc.ProfileDomain.set_current(domain)
    domain.begin_frame()
    yield domain
    cc.ProfileDomain.set_current(cc.ProfileDomain.main())
    cc.set_profiling(False)
