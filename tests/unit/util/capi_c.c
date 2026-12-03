/* SPDX-License-Identifier: BSD-3-Clause */
#include <string.h>

#include "chrono_compute/util/capi.h"

int chrono_compute_c_check_util(void) {
    const char* version = chrono_compute_version();
    return version != NULL && strlen(version) > 0 && chrono_compute_last_error() != NULL &&
           CHRONO_COMPUTE_OK == 0 && CHRONO_COMPUTE_DEVICE_LOST == 4;
}
