// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/metal/MetalContext.h"

#include <algorithm>
#include <utility>

#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/core/Logger.h"

namespace chrono_compute {

namespace {

NS::SharedPtr<MTL4::Compiler> CreateCompiler(MTL::Device& device)
{
    const MetalPool pool;
    const auto desc = NS::TransferPtr(MTL4::CompilerDescriptor::alloc()->init());

    NS::Error* error = nullptr;
    auto compiler = NS::TransferPtr(device.newCompiler(desc.get(), &error));
    if (!compiler)
        throw DriverError("Creating a Metal compiler failed, {}", DescribeMetalError(error));
    return compiler;
}

NS::SharedPtr<MTL::ResidencySet> CreateResidencySet(MTL::Device& device)
{
    const MetalPool pool;
    const auto desc = NS::TransferPtr(MTL::ResidencySetDescriptor::alloc()->init());

    NS::Error* error = nullptr;
    auto residency = NS::TransferPtr(device.newResidencySet(desc.get(), &error));
    if (!residency)
        throw DriverError("Creating a residency set failed, {}", DescribeMetalError(error));
    return residency;
}

}  // namespace

MetalPool::MetalPool()
    : m_pool(NS::AutoreleasePool::alloc()->init())
{
}

MetalPool::~MetalPool()
{
    m_pool->release();
}

std::string DescribeMetalError(const NS::Error* error)
{
    return error ? error->localizedDescription()->utf8String() : "Metal gave no reason";
}

MetalContext::MetalContext(std::string alias, NS::SharedPtr<MTL::Device> device)
    : m_alias(std::move(alias)),
      m_device(std::move(device)),
      m_compiler(CreateCompiler(*m_device.get())),
      m_memory(CreateResidencySet(*m_device.get()))
{
}

const std::string& MetalContext::GetAlias() const
{
    return m_alias;
}

MTL::Device& MetalContext::GetDevice() const
{
    return *m_device.get();
}

MTL4::Compiler& MetalContext::GetCompiler() const
{
    return *m_compiler.get();
}

NS::SharedPtr<MTL::Buffer> MetalContext::Allocate(size_t size, MTL::ResourceOptions options) const
{
    constexpr size_t smallest_allocation = 1;
    const MetalPool pool;
    auto buffer = NS::TransferPtr(m_device->newBuffer(
        std::max(size, smallest_allocation), options | MTL::ResourceHazardTrackingModeUntracked
    ));
    if (!buffer)
        throw OutOfMemoryError("{} could not allocate {} bytes", m_alias, size);

    AddMemory(*buffer.get());
    return buffer;
}

void MetalContext::AddMemory(const MTL::Allocation& memory) const
{
    const std::lock_guard<std::mutex> lock(m_memory_mutex);
    m_memory->addAllocation(&memory);
    m_has_memory_changes = true;
}

void MetalContext::RemoveMemory(const MTL::Allocation& memory) const
{
    const std::lock_guard<std::mutex> lock(m_memory_mutex);
    m_memory->removeAllocation(&memory);
    m_has_memory_changes = true;
}

void MetalContext::AttachMemory(MTL4::CommandQueue& queue) const
{
    queue.addResidencySet(m_memory.get());
}

void MetalContext::CommitMemory() const
{
    const std::lock_guard<std::mutex> lock(m_memory_mutex);
    if (!m_has_memory_changes)
        return;

    m_memory->commit();
    m_has_memory_changes = false;
}

void MetalContext::ReportFailure(const std::string& reason) const
{
    LogError("Work on {} failed, {}", m_alias, reason);
    const std::lock_guard<std::mutex> lock(m_failure_mutex);
    m_failure = reason;
}

void MetalContext::RequireNoFailure() const
{
    const std::lock_guard<std::mutex> lock(m_failure_mutex);
    if (!m_failure.empty())
        throw DriverError("Work on {} failed, {}", m_alias, m_failure);
}

}  // namespace chrono_compute
