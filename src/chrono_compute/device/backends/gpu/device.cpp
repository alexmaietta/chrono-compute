// SPDX-License-Identifier: BSD-3-Clause
#include <memory>
#include <string>
#include <vector>

#include "chrono_compute/device/backends/gpu/gpu.h"
#include "chrono_compute/util/error.h"

namespace chrono_compute::device::backends::gpu {
namespace {

class GpuProvider final : public BackendProvider {
  public:
    GpuProvider(Backend kind, KernelTarget target) : m_kind(kind), m_target(target) {}

    Backend Kind() const override {
        return m_kind;
    }

    KernelTarget Target() const override {
        return m_target;
    }

    std::vector<AdapterInfo> ListAdapters() const override {
        return {};
    }

    std::unique_ptr<BackendDevice> CreateDevice(const AdapterInfo&, Health&) const override {
        util::ThrowUnimplemented(std::string(BackendName(m_kind)) + " devices");
    }

  private:
    Backend m_kind;
    KernelTarget m_target;
};

} // namespace

const BackendProvider& GetCudaProvider() {
    static const GpuProvider kProvider(Backend::Cuda, KernelTarget::Cuda);
    return kProvider;
}

const BackendProvider& GetHipProvider() {
    static const GpuProvider kProvider(Backend::Hip, KernelTarget::Hip);
    return kProvider;
}

} // namespace chrono_compute::device::backends::gpu
