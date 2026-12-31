// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <string>

#include "chrono_compute/runtime/backends/cuda_hip/DriverCompiler.h"
#include "chrono_compute/runtime/backends/cuda_hip/RtcLibrary.h"

namespace chrono_compute {

class Hiprtc : public DriverCompiler {
  public:
    Hiprtc();

    std::string Describe(const CompileRequest& request) const override;
    std::string Compile(const CompileRequest& request) const override;

  private:
    RtcLibrary m_library;
    RtcProgramReader m_code;
};

}  // namespace chrono_compute
