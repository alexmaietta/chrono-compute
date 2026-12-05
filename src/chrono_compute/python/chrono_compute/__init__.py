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


def _register_submodules(parent: ModuleType) -> None:
    for value in vars(parent).values():
        ours = isinstance(value, ModuleType) and value.__name__.startswith(__name__ + ".")
        if ours and value.__name__ not in sys.modules:
            sys.modules[value.__name__] = value
            _register_submodules(value)


_register_submodules(_chrono_compute)

__version__ = util.get_build_info().full_version

__all__ = ["__version__", "device", "profiler", "tensor", "util"]
