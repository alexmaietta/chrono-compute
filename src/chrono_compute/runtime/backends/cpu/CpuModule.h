// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <memory>

#include "chrono_compute/runtime/backends/KernelCode.h"
#include "chrono_compute/runtime/core/Library.h"

namespace chrono_compute {

class CpuModule {
  public:
    explicit CpuModule(const KernelCode& code);

    CpuGroupRunner GetRunner() const;

  private:
    std::unique_ptr<const Library> m_library;
    CpuGroupRunner m_runner;
};

}  // namespace chrono_compute
