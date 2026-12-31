# SPDX-License-Identifier: BSD-3-Clause
import os
import sys
from pathlib import Path

if sys.platform == "win32":
    os.add_dll_directory(str(Path(__file__).parent / "bin"))

from ._chrono_compute import *  # noqa: F403

# isort: split
from . import autodiff, cpu, cuda, display, graphics, image, optim, types, utils, vulkan  # noqa: F401
from ._chrono_compute import get_build_info
from ._structs import struct as struct
from .double_float import DoubleFloat as DoubleFloat
from .heightfield import HeightfieldRegion as HeightfieldRegion
from .types import *  # noqa: F403

__version__ = get_build_info().full_version
