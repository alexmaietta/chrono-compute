// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <cstdint>
#include <mutex>
#include <string>

#include <Metal/MTL4AccelerationStructure.hpp>
#include <Metal/Metal.hpp>

namespace chrono_compute {

class MetalPool {
  public:
    MetalPool();
    ~MetalPool();

    MetalPool(const MetalPool&) = delete;
    MetalPool& operator=(const MetalPool&) = delete;

  private:
    NS::AutoreleasePool* m_pool;
};

std::string DescribeMetalError(const NS::Error* error);

class MetalContext {
  public:
    MetalContext(std::string alias, NS::SharedPtr<MTL::Device> device);

    const std::string& GetAlias() const;
    MTL::Device& GetDevice() const;
    MTL4::Compiler& GetCompiler() const;

    NS::SharedPtr<MTL::Buffer> Allocate(size_t size, MTL::ResourceOptions options) const;
    void AddMemory(const MTL::Allocation& memory) const;
    void RemoveMemory(const MTL::Allocation& memory) const;
    void AttachMemory(MTL4::CommandQueue& queue) const;
    void CommitMemory() const;

    void ReportFailure(const std::string& reason) const;
    void RequireNoFailure() const;

  private:
    std::string m_alias;
    NS::SharedPtr<MTL::Device> m_device;
    NS::SharedPtr<MTL4::Compiler> m_compiler;
    NS::SharedPtr<MTL::ResidencySet> m_memory;
    mutable std::mutex m_memory_mutex;
    mutable bool m_has_memory_changes = false;
    mutable std::string m_failure;
    mutable std::mutex m_failure_mutex;
};

}  // namespace chrono_compute
