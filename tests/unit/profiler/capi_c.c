/* SPDX-License-Identifier: BSD-3-Clause */
#include "chrono_compute/profiler/capi.h"

int chrono_compute_c_check_profiler(void) {
    chrono_compute_zone zone = chrono_compute_zone_named("from c");
    chrono_compute_zone_begin(zone);
    chrono_compute_counter(zone, 2.0);
    chrono_compute_mark(zone);
    chrono_compute_zone_end();
    return chrono_compute_profiler_report(CHRONO_COMPUTE_REPORT_TEXT, NULL, 0) > 0;
}
