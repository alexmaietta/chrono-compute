# SPDX-License-Identifier: BSD-3-Clause
import os
from importlib.metadata import version

__version__ = version("chrono-compute-libs")
__all__ = ["__version__", "bin_dir"]


def bin_dir() -> str:
    return os.path.join(os.path.dirname(os.path.abspath(__file__)), "bin")
