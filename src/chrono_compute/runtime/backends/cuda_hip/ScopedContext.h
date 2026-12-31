// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <string>

#include "chrono_compute/runtime/backends/cuda_hip/DriverApi.h"

namespace chrono_compute {

class ScopedContext {
  public:
    ScopedContext(const DriverApi& api, void* context, const std::string& alias);
    ~ScopedContext();

    ScopedContext(const ScopedContext&) = delete;
    ScopedContext& operator=(const ScopedContext&) = delete;

    int GetErrorCode() const;

  private:
    const DriverApi& m_api;
    const std::string& m_alias;
    void* m_previous = nullptr;
    int m_error_code = 0;
    bool m_has_switched = false;
};

}  // namespace chrono_compute
