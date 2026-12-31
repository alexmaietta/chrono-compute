// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <string>
#include <vector>

#include "chrono_compute/runtime/backends/cuda_hip/DriverCompiler.h"
#include "chrono_compute/runtime/backends/cuda_hip/RtcLibrary.h"

namespace chrono_compute {

class Nvrtc : public DriverCompiler {
  public:
    Nvrtc();

    std::string Describe(const CompileRequest& request) const override;
    std::string Compile(const CompileRequest& request) const override;

  private:
    std::vector<int> ListArchs() const;
    bool SupportsArch(const std::string& arch) const;
    int FindNewestArchBelow(const std::string& arch) const;
    std::vector<std::string> ListOptions(const CompileRequest& request) const;

    RtcLibrary m_library;
    RtcProgramReader m_cubin;
    RtcProgramReader m_ptx;
    std::vector<int> m_archs;
};

}  // namespace chrono_compute
