# SPDX-License-Identifier: BSD-3-Clause
from collections.abc import Iterator
from pathlib import Path

import pytest

import chrono_compute as cc

SOURCE = """
[shader("compute")]
[numthreads(1, 1, 1)]
void Empty(uint3 thread: SV_DispatchThreadID)
{
}
"""


@pytest.fixture
def cache_directory(tmp_path: Path) -> Iterator[Path]:
    previous = cc.get_kernel_cache_directory()
    previous_size_limit = cc.get_kernel_cache_size_limit()
    cc.set_kernel_cache_directory(tmp_path)
    yield tmp_path
    cc.set_kernel_cache_directory(previous)
    cc.set_kernel_cache_size_limit(previous_size_limit)


def test_stores_and_clears_module_entries(cache_directory: Path) -> None:
    module = cc.Module(SOURCE)

    assert cc.get_kernel_cache_directory() == cache_directory
    assert [entry.name[: -len("_0000000")] for entry in cache_directory.glob("cc_*")] == [
        f"cc_{module.name}"
    ]

    cc.clear_kernel_cache()

    assert list(cache_directory.glob("cc_*")) == []


def test_names_modules_after_the_calling_python_module(cache_directory: Path) -> None:
    assert cc.Module(SOURCE).name == __name__
    assert cc.Module(SOURCE, name="physics").name == "physics"


def test_keeps_only_the_newest_entry_under_a_zero_size_limit(cache_directory: Path) -> None:
    cc.set_kernel_cache_size_limit(0)

    cc.Module(SOURCE, name="first")
    cc.Module(SOURCE, name="second")

    assert cc.get_kernel_cache_size_limit() == 0
    assert [entry.name[: -len("_0000000")] for entry in cache_directory.glob("cc_*")] == [
        "cc_second"
    ]
