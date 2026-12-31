// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <string>

namespace chrono_compute {

class IKernel {
  public:
    virtual ~IKernel() = default;

    virtual const std::string& GetName() const = 0;
    virtual size_t GetParameterSize() const = 0;
};

}  // namespace chrono_compute
