// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <memory>
#include <string>
#include <vector>

#include "chrono_compute/runtime/backends/IKernel.h"
#include "chrono_compute/runtime/backends/KernelCode.h"
#include "chrono_compute/runtime/backends/cuda_hip/DriverModule.h"

namespace chrono_compute {

class DriverKernel : public IKernel {
  public:
    DriverKernel(
        std::shared_ptr<const DriverContext> context,
        const KernelCode& code,
        const IndexFaultRange& faults
    );

    const std::string& GetName() const override;
    size_t GetParameterSize() const override;
    const std::vector<size_t>& GetParameterOffsets() const;
    const std::array<uint32_t, 3>& GetBlockShape() const;
    void* GetFunction() const;

  private:
    std::string m_name;
    size_t m_parameter_size;
    std::vector<size_t> m_parameter_offsets;
    std::array<uint32_t, 3> m_block_shape;
    DriverModule m_module;
    void* m_function;
};

}  // namespace chrono_compute
