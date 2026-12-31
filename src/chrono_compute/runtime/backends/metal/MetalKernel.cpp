// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/metal/MetalKernel.h"

#include <utility>

#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/core/Logger.h"
#include "chrono_compute/runtime/core/Stopwatch.h"

namespace chrono_compute {

namespace {

MTL::Size MakeSize(const std::array<uint32_t, 3>& shape)
{
    return MTL::Size(shape[0], shape[1], shape[2]);
}

NS::SharedPtr<MTL::ComputePipelineState> CreatePipeline(
    const MetalContext& context,
    const KernelCode& code
)
{
    const MetalPool pool;
    const Stopwatch stopwatch;
    const auto desc = NS::TransferPtr(MTL4::ComputePipelineDescriptor::alloc()->init());
    desc->setLabel(NS::String::string(code.name, NS::UTF8StringEncoding));
    desc->setComputeFunctionDescriptor(CompileFunction(context, code).get());
    desc->setRequiredThreadsPerThreadgroup(MakeSize(code.block_shape));

    NS::Error* error = nullptr;
    const MTL4::CompilerTaskOptions* const default_options = nullptr;
    auto pipeline = NS::TransferPtr(
        context.GetCompiler().newComputePipelineState(desc.get(), default_options, &error)
    );
    if (!pipeline)
        throw DriverError(
            "Metal could not make a pipeline for {}, {}", code.name, DescribeMetalError(error)
        );

    LogDebug(
        "Kernel {} load on device '{}' took {}",
        code.name,
        context.GetAlias(),
        stopwatch.FormatElapsed()
    );
    return pipeline;
}

}  // namespace

MetalKernel::MetalKernel(
    const MetalContext& context,
    const KernelCode& code,
    std::optional<uint64_t> index_fault_block
)
    : m_name(code.name),
      m_block_shape(code.block_shape),
      m_parameters(code, index_fault_block),
      m_pipeline(CreatePipeline(context, code))
{
}

const std::string& MetalKernel::GetName() const
{
    return m_name;
}

size_t MetalKernel::GetParameterSize() const
{
    return m_parameters.GetSize();
}

const MetalShaderParameters& MetalKernel::GetParameters() const
{
    return m_parameters;
}

MTL::Size MetalKernel::GetBlockShape() const
{
    return MakeSize(m_block_shape);
}

const MTL::ComputePipelineState& MetalKernel::GetPipeline() const
{
    return *m_pipeline.get();
}

MetalInternalKernel::MetalInternalKernel(
    std::shared_ptr<const MetalContext> context,
    const KernelCode& code
)
    : m_context(std::move(context)),
      m_code(code)
{
}

const MetalKernel& MetalInternalKernel::Get()
{
    std::call_once(m_created, [this] { m_kernel.emplace(*m_context, m_code, std::nullopt); });
    return *m_kernel;
}

}  // namespace chrono_compute
