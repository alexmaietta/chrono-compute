// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <string>
#include <string_view>

#include "chrono_compute/runtime/types/Prelude.h"

namespace chrono_compute {

struct CompileRequest {
    std::string source;
    std::string arch;
    uint32_t max_registers = unlimited_registers;
};

class DriverCompiler {
  public:
    virtual ~DriverCompiler() = default;

    virtual std::string Describe(const CompileRequest& request) const = 0;
    virtual std::string Compile(const CompileRequest& request) const = 0;
};

std::string CompleteSource(std::string_view kernels);
std::string ComposeSource(std::string_view kernels, std::string_view kernel_name);

}  // namespace chrono_compute
