// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>

#include "chrono_compute/runtime/backends/IKernel.h"
#include "chrono_compute/runtime/backends/KernelCode.h"
#include "chrono_compute/runtime/backends/cpu/CpuModule.h"
#include "chrono_compute/runtime/backends/cpu/CpuPool.h"

namespace chrono_compute {

struct CpuIndexFaults {
    uint64_t address;
    size_t count;
};

class CpuKernel : public IKernel {
  public:
    CpuKernel(const KernelCode& code, const CpuIndexFaults& index_faults);

    const std::string& GetName() const override;
    size_t GetParameterSize() const override;

    void Run(
        CpuPool& pool,
        const std::array<uint32_t, 3>& group_count,
        const std::byte* parameters
    ) const;

  private:
    struct Globals {
        uint64_t kernel_hash;
        CpuIndexFaults index_faults;
        uint32_t texture_paths;
    };

    std::string m_name;
    size_t m_parameter_size;
    CpuModule m_module;
    Globals m_globals;
};

}  // namespace chrono_compute
