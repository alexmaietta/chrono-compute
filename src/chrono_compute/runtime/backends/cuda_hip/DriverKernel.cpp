// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/cuda_hip/DriverKernel.h"

#include <utility>

namespace chrono_compute {

DriverKernel::DriverKernel(
    std::shared_ptr<const DriverContext> context,
    const KernelCode& code,
    const IndexFaultRange& faults
)
    : m_name(code.name),
      m_parameter_size(code.parameter_size),
      m_parameter_offsets(code.parameter_offsets, code.parameter_offsets + code.parameter_count),
      m_block_shape(code.block_shape),
      m_module(std::move(context), code),
      m_function(m_module.FindFunction(code.name))
{
    m_module.BindGlobals(code, faults);
}

const std::string& DriverKernel::GetName() const
{
    return m_name;
}

size_t DriverKernel::GetParameterSize() const
{
    return m_parameter_size;
}

const std::vector<size_t>& DriverKernel::GetParameterOffsets() const
{
    return m_parameter_offsets;
}

const std::array<uint32_t, 3>& DriverKernel::GetBlockShape() const
{
    return m_block_shape;
}

void* DriverKernel::GetFunction() const
{
    return m_function;
}

}  // namespace chrono_compute
