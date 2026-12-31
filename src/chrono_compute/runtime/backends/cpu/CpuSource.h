// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <array>
#include <cstddef>
#include <cstdint>
#include <string>
#include <string_view>
#include <vector>

namespace chrono_compute {

struct CpuEntryPoint {
    std::string name;
    std::array<uint32_t, 3> block_shape;
    std::vector<size_t> parameter_offsets;
};

struct CpuKernels {
    std::string name;
    std::string_view cuda_source;
    std::vector<CpuEntryPoint> entry_points;
};

struct CpuRunners {
    std::string declarations;
    std::string name_space;
};

std::string NameCpuRunner(const std::string& kernel);
std::string DeclareCpuRunner(const std::string& kernel);
std::string MakeCpuSource(const CpuRunners& runners, const std::vector<CpuKernels>& modules);

}  // namespace chrono_compute
