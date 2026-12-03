// SPDX-License-Identifier: BSD-3-Clause
#include <nanobind/nanobind.h>

NB_MODULE(_chrono_compute, module) {
    module.attr("__version__") = CHRONO_COMPUTE_PYTHON_VERSION;
}
