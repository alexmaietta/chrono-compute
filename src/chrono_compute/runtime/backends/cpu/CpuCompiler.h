// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <string>

namespace chrono_compute {

class CpuCompiler {
  public:
    CpuCompiler();

    const std::string& Describe() const;
    std::string Compile(const std::string& name, const std::string& source) const;

  private:
    std::string m_command;
    std::string m_description;
};

}  // namespace chrono_compute
