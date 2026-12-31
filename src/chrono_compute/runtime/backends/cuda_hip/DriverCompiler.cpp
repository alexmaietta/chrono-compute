// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/cuda_hip/DriverCompiler.h"

#include "DriverPrelude.h"

namespace chrono_compute {

std::string CompleteSource(std::string_view kernels)
{
    std::string source;
    for (const std::string_view part : driver_prelude)
        source.append(part);
    source.append(kernels);

    const bool has_globals = kernels.find("SLANG_globalParams") != std::string_view::npos;
    if (has_globals)
        source.append(
            "\nextern \"C\" { __constant__ decltype(SLANG_globalParams) SLANG_globalParams; }\n"
        );
    return source;
}

std::string ComposeSource(std::string_view kernels, std::string_view kernel_name)
{
    constexpr std::string_view entry_point = "extern \"C\" __global__ void ";
    constexpr std::string_view unused_function = "static __device__ void ";
    const std::string selected = std::string(kernel_name) + "(";

    std::string source;
    size_t begin = 0;
    for (size_t end = kernels.find(entry_point); end != std::string_view::npos;
         end = kernels.find(entry_point, begin))
    {
        source.append(kernels.substr(begin, end - begin));
        begin = end + entry_point.size();

        const bool is_selected = kernels.substr(begin, selected.size()) == selected;
        source.append(is_selected ? entry_point : unused_function);
    }
    source.append(kernels.substr(begin));
    return CompleteSource(source);
}

}  // namespace chrono_compute
