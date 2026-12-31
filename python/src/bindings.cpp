// SPDX-License-Identifier: BSD-3-Clause

#include <nanobind/nanobind.h>

#include "bindings.h"
#include "chrono_compute/python/properties.h"

NB_MODULE(_chrono_compute, module)
{
#ifdef Py_GIL_DISABLED
    nanobind::set_leak_warnings(false);
#endif

    chrono_compute::python::BindCore(module);
    chrono_compute::python::BindTypes(module);
    chrono_compute::python::BindValues(module);
    chrono_compute::python::BindMath(module);
    chrono_compute::python::BindProfiler(module);
    chrono_compute::python::BindDevices(module);
    chrono_compute::python::BindArrays(module);
    chrono_compute::python::BindIndexedArrays(module);
    chrono_compute::python::BindTape(module);
    chrono_compute::python::BindAutodiff(module);
    chrono_compute::python::BindOptim(module);
    chrono_compute::python::BindModules(module);
    chrono_compute::python::BindUtils(module);
    chrono_compute::python::BindBvh(module);
    chrono_compute::python::BindHashGrid(module);
    chrono_compute::python::BindCollections(module);
    chrono_compute::python::BindMesh(module);
    chrono_compute::python::BindHeightfield(module);
    chrono_compute::python::BindGraphics(module);
    chrono_compute::python::BindDisplay(module);
    chrono_compute::python::BindTextures(module);
    chrono_compute::python::BindVolume(module);
    chrono_compute::python::BindImage(module);
    chrono_compute::python::BindCpu(module);
    chrono_compute::python::BindCuda(module);
    chrono_compute::python::BindVulkan(module);
    chrono_compute::python::NameProperties(module);
}
