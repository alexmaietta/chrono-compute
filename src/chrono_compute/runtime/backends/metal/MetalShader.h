// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <vector>

#include "chrono_compute/runtime/backends/KernelCode.h"
#include "chrono_compute/runtime/backends/metal/MetalContext.h"

namespace chrono_compute {

struct MetalBindings {
    NS::SharedPtr<MTL4::ArgumentTable> kernel;
    NS::SharedPtr<MTL4::ArgumentTable> vertex;
    NS::SharedPtr<MTL4::ArgumentTable> fragment;
};

MetalBindings CreateBindings(MTL::Device& device);

NS::SharedPtr<MTL4::FunctionDescriptor> CompileFunction(
    const MetalContext& context,
    const KernelCode& code
);

class MetalShaderParameters {
  public:
    MetalShaderParameters(const KernelCode& code, std::optional<uint64_t> index_fault_block);

    size_t GetSize() const;
    size_t GetPackedSize() const;
    void Pack(const void* parameters, std::byte* packed) const;
    void Bind(MTL4::ArgumentTable& arguments, uint64_t packed_parameters) const;

  private:
    size_t m_size;
    uint32_t m_slot;
    std::vector<ParameterMove> m_moves;
    std::optional<uint64_t> m_index_fault_block;
};

}  // namespace chrono_compute
