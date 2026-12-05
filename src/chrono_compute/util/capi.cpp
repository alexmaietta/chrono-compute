// SPDX-License-Identifier: BSD-3-Clause
#include "chrono_compute/util/capi.h"

#include <string>

#include "chrono_compute/util/capi_call.h"
#include "chrono_compute/util/version.h"

namespace chrono_compute::capi {
namespace {

thread_local std::string t_lastError;

}

void RecordError(std::string_view message) {
    t_lastError.assign(message);
}

void ClearError() noexcept {
    t_lastError.clear();
}

const char* LastError() noexcept {
    return t_lastError.c_str();
}

} // namespace chrono_compute::capi

extern "C" {

const char* chrono_compute_last_error(void) {
    return chrono_compute::capi::LastError();
}

const char* chrono_compute_version(void) {
    static const std::string kVersion(chrono_compute::util::GetBuildInfo().fullVersion);
    return kVersion.c_str();
}
}
