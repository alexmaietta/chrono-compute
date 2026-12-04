/* SPDX-License-Identifier: BSD-3-Clause */
#ifndef CHRONO_COMPUTE_PROFILER_CAPI_H
#define CHRONO_COMPUTE_PROFILER_CAPI_H

#include <stddef.h>
#include <stdint.h>

#include "chrono_compute/profiler_export.h"

#ifdef __cplusplus
extern "C" {
#endif

typedef uint32_t chrono_compute_zone;
typedef uint32_t chrono_compute_domain;

typedef enum chrono_compute_report_format {
    CHRONO_COMPUTE_REPORT_TEXT = 0,
    CHRONO_COMPUTE_REPORT_JSON = 1,
    CHRONO_COMPUTE_REPORT_TRACE = 2
} chrono_compute_report_format;

CHRONO_COMPUTE_PROFILER_API void chrono_compute_profiler_set_enabled(int enabled);
CHRONO_COMPUTE_PROFILER_API int chrono_compute_profiler_enabled(void);

CHRONO_COMPUTE_PROFILER_API chrono_compute_zone chrono_compute_zone_named(const char* name);
CHRONO_COMPUTE_PROFILER_API void chrono_compute_zone_begin(chrono_compute_zone zone);
CHRONO_COMPUTE_PROFILER_API void chrono_compute_zone_end(void);

CHRONO_COMPUTE_PROFILER_API void chrono_compute_counter(chrono_compute_zone zone, double value);
CHRONO_COMPUTE_PROFILER_API void chrono_compute_mark(chrono_compute_zone zone);

CHRONO_COMPUTE_PROFILER_API chrono_compute_domain chrono_compute_domain_named(const char* name);
CHRONO_COMPUTE_PROFILER_API void chrono_compute_set_thread_domain(chrono_compute_domain domain);
CHRONO_COMPUTE_PROFILER_API void chrono_compute_set_thread_name(const char* name);
CHRONO_COMPUTE_PROFILER_API void chrono_compute_begin_frame(chrono_compute_domain domain);

CHRONO_COMPUTE_PROFILER_API size_t
chrono_compute_profiler_report(chrono_compute_report_format format, char* buffer, size_t capacity);

#ifdef __cplusplus
}
#endif

#endif
