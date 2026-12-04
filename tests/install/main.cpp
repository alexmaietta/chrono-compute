// SPDX-License-Identifier: BSD-3-Clause
#include <cstdint>
#include <vector>

#include <fmt/format.h>

#include "chrono_compute/device/runtime.h"
#include "chrono_compute/profiler/frame.h"
#include "chrono_compute/profiler/record.h"
#include "chrono_compute/tensor/dlpack.h"
#include "chrono_compute/tensor/operations.h"
#include "chrono_compute/util/environment.h"
#include "chrono_compute/util/error.h"
#include "chrono_compute/util/log.h"
#include "chrono_compute/util/retirement.h"
#include "chrono_compute/util/span.h"
#include "chrono_compute/util/text.h"
#include "chrono_compute/util/version.h"
#include "install_kernels/twice.h"

using namespace chrono_compute;

int main() {
    const util::BuildInfo& build = util::GetBuildInfo();

    int released = 0;
    util::Retirement retirement;
    retirement.Retire([&] { ++released; });

    const int values[] = {1, 2, 3};
    const util::Span<const int> span(values);

    profiler::SetEnabled(true);
    profiler::BeginFrame();
    {
        CHRONO_COMPUTE_ZONE("install");
    }
    profiler::BeginFrame();
    const size_t zones = profiler::GetFrames().back().zones.size();

    const std::vector<uint32_t> words = {7, 11};
    const device::ScopedDevice cpu(device::Device::Create({device::Backend::Cpu}));
    const bool roundTrips = device::Read<uint32_t>(device::CreateBuffer(words)->All()) == words;

    const tensor::Tensor batch = tensor::Zeros(tensor::DType::Float32, {2, 6, 4});
    const bool tensors =
        batch.Slice(2, 0, 3).Reshape({2, 3, 2, 3}).Strides() == tensor::Axes{24, 8, 4, 1} &&
        tensor::FromDLPack(tensor::ToDLPack(batch)).Address() == batch.Address();

    const bool kernels =
        install::kernels::Twice.ParamBytes() == sizeof(install::kernels::TwiceParams) &&
        install::kernels::twice.code.size() > 0;

    const bool right = !build.fullVersion.empty() && released == 1 && span.size() == 3 &&
                       zones == 1 && roundTrips && tensors && kernels &&
                       util::FormatCount(2, "device") == "2 devices" &&
                       fmt::format("{} {}", "util", 2) == "util 2";
    fmt::print("chrono_compute {} {}\n", build.fullVersion, right ? "works" : "is WRONG");
    return right ? 0 : 1;
}
