# SPDX-License-Identifier: BSD-3-Clause
import importlib.util
import os
import sys
from types import ModuleType

if sys.platform == "win32" and importlib.util.find_spec("chrono_compute_libs") is not None:
    import chrono_compute_libs

    os.add_dll_directory(chrono_compute_libs.bin_dir())

from . import _chrono_compute
from ._chrono_compute import device, profiler, tensor, util

sys.modules.update(
    {
        value.__name__: value
        for value in vars(_chrono_compute).values()
        if isinstance(value, ModuleType)
    }
)

__version__ = util.get_build_info().full_version

__all__ = ["__version__", "device", "profiler", "tensor", "util"]
