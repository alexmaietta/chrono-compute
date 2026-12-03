/* SPDX-License-Identifier: BSD-3-Clause */
#ifndef CHRONO_COMPUTE_UTIL_CAPI_H
#define CHRONO_COMPUTE_UTIL_CAPI_H

#include "chrono_compute/util_export.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef enum chrono_compute_status {
    CHRONO_COMPUTE_OK = 0,
    CHRONO_COMPUTE_ERROR = 1,
    CHRONO_COMPUTE_INVALID_ARGUMENT = 2,
    CHRONO_COMPUTE_UNSUPPORTED = 3,
    CHRONO_COMPUTE_DEVICE_LOST = 4,
    CHRONO_COMPUTE_OUT_OF_MEMORY = 5
} chrono_compute_status;

CHRONO_COMPUTE_UTIL_API const char* chrono_compute_last_error(void);

CHRONO_COMPUTE_UTIL_API const char* chrono_compute_version(void);

#ifdef __cplusplus
}
#endif

#endif
