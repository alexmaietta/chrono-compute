// SPDX-License-Identifier: BSD-3-Clause
#include <memory>
#include <vector>

#include "chrono_compute/device/backends/metal/metal.h"
#include "chrono_compute/util/error.h"

namespace chrono_compute::device::backends::metal {
namespace {

class MetalProvider final : public BackendProvider {
  public:
    Backend Kind() const override {
        return Backend::Metal;
    }

    KernelTarget Target() const override {
        return KernelTarget::Metal;
    }

    std::vector<AdapterInfo> ListAdapters() const override {
        return {};
    }

    std::unique_ptr<BackendDevice> CreateDevice(const AdapterInfo&, Health&) const override {
        util::ThrowUnimplemented("metal devices");
    }
};

} // namespace

const BackendProvider& GetProvider() {
    static const MetalProvider kProvider;
    return kProvider;
}

} // namespace chrono_compute::device::backends::metal
