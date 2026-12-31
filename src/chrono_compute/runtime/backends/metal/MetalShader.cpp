// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/metal/MetalShader.h"

#include <algorithm>
#include <cstring>
#include <string>
#include <string_view>

#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/types/IndexFault.h"

namespace chrono_compute {

namespace {

NS::SharedPtr<MTL4::ArgumentTable> CreateArgumentTable(MTL::Device& device)
{
    constexpr NS::UInteger faults_and_parameters = 2;
    const auto desc = NS::TransferPtr(MTL4::ArgumentTableDescriptor::alloc()->init());
    desc->setMaxBufferBindCount(faults_and_parameters);

    NS::Error* error = nullptr;
    auto bindings = NS::TransferPtr(device.newArgumentTable(desc.get(), &error));
    if (!bindings)
        throw DriverError("Creating an argument table failed, {}", DescribeMetalError(error));
    return bindings;
}

NS::SharedPtr<MTL::Library> CompileLibrary(const MetalContext& context, const KernelCode& code)
{
    const std::string_view kernel(static_cast<const char*>(code.metal.source), code.metal.size);
    const std::string source = "#pragma METAL fp contract(off)\n" + std::string(kernel);

    const auto options = NS::TransferPtr(MTL::CompileOptions::alloc()->init());
    options->setLanguageVersion(MTL::LanguageVersion4_0);
    options->setMathMode(MTL::MathModeSafe);
    options->setMathFloatingPointFunctions(MTL::MathFloatingPointFunctionsPrecise);

    const auto desc = NS::TransferPtr(MTL4::LibraryDescriptor::alloc()->init());
    desc->setSource(NS::String::string(source.c_str(), NS::UTF8StringEncoding));
    desc->setName(NS::String::string(code.name, NS::UTF8StringEncoding));
    desc->setOptions(options.get());

    NS::Error* error = nullptr;
    auto library = NS::TransferPtr(context.GetCompiler().newLibrary(desc.get(), &error));
    if (!library)
        throw DriverError("Metal could not compile {}\n{}", code.name, DescribeMetalError(error));
    return library;
}

NS::SharedPtr<MTL4::FunctionDescriptor> DescribeFunction(
    const MTL::Library& library,
    const KernelCode& code
)
{
    const auto function = NS::TransferPtr(MTL4::LibraryFunctionDescriptor::alloc()->init());
    function->setLibrary(&library);
    function->setName(NS::String::string(code.name, NS::UTF8StringEncoding));

    const auto constants = NS::TransferPtr(MTL::FunctionConstantValues::alloc()->init());
    constants->setConstantValue(
        &code.hash, MTL::DataTypeULong, static_cast<NS::UInteger>(kernel_hash_constant)
    );
    constants->setConstantValue(
        &code.texture_paths, MTL::DataTypeUInt, static_cast<NS::UInteger>(texture_paths_constant)
    );

    const auto specialized = NS::TransferPtr(MTL4::SpecializedFunctionDescriptor::alloc()->init());
    specialized->setFunctionDescriptor(function.get());
    specialized->setConstantValues(constants.get());
    return NS::RetainPtr<MTL4::FunctionDescriptor>(specialized.get());
}

}  // namespace

MetalBindings CreateBindings(MTL::Device& device)
{
    return {CreateArgumentTable(device), CreateArgumentTable(device), CreateArgumentTable(device)};
}

NS::SharedPtr<MTL4::FunctionDescriptor> CompileFunction(
    const MetalContext& context,
    const KernelCode& code
)
{
    if (code.metal.size == 0)
        throw UnsupportedError("{} has no code for {}", code.name, context.GetAlias());

    const NS::SharedPtr<MTL::Library> library = CompileLibrary(context, code);
    return DescribeFunction(*library.get(), code);
}

MetalShaderParameters::MetalShaderParameters(
    const KernelCode& code,
    std::optional<uint64_t> index_fault_block
)
    : m_size(code.parameter_size),
      m_slot(code.metal.parameter_slot),
      m_moves(
          code.metal.parameter_moves,
          code.metal.parameter_moves + code.metal.parameter_move_count
      ),
      m_index_fault_block(index_fault_block)
{
}

size_t MetalShaderParameters::GetSize() const
{
    return m_size;
}

size_t MetalShaderParameters::GetPackedSize() const
{
    size_t size = 0;
    for (const ParameterMove& move : m_moves)
        size = std::max(size, move.target + move.size);

    constexpr size_t largest_alignment = 16;
    return (size + largest_alignment - 1) / largest_alignment * largest_alignment;
}

void MetalShaderParameters::Pack(const void* parameters, std::byte* packed) const
{
    const auto* source = static_cast<const std::byte*>(parameters);
    for (const ParameterMove& move : m_moves)
        std::memcpy(packed + move.target, source + move.source, move.size);
}

void MetalShaderParameters::Bind(MTL4::ArgumentTable& arguments, uint64_t packed_parameters) const
{
    const bool takes_index_faults = m_slot != index_fault_binding;
    if (takes_index_faults && m_index_fault_block)
        arguments.setAddress(*m_index_fault_block, index_fault_binding);
    if (!m_moves.empty())
        arguments.setAddress(packed_parameters, m_slot);
}

}  // namespace chrono_compute
