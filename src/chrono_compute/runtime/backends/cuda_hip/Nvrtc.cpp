// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/cuda_hip/Nvrtc.h"

#include <algorithm>

#include "chrono_compute/runtime/core/Error.h"

namespace chrono_compute {

namespace {

LibrarySearch SearchNvrtc()
{
#if defined(_WIN32)
    LibrarySearch search("nvrtc64_");
#else
    LibrarySearch search("nvrtc");
#endif
    search.AddOverride("CHRONO_COMPUTE_NVRTC_PATH");
    search.AddLoaded();
    search.AddWheel("nvidia/cu13");
    search.AddWheel("nvidia/cuda_nvrtc");
    search.AddRoot("CUDA_PATH");
    search.AddRoot("CUDA_HOME");
    search.AddSystem({13, 12});
    search.AddDirectory("/usr/local/cuda/lib64");
    return search;
}

int ParseArch(const std::string& arch)
{
    return std::stoi(arch.substr(arch.find('_') + 1));
}

}  // namespace

Nvrtc::Nvrtc()
    : m_library(SearchNvrtc(), "nvrtc"),
      m_cubin(m_library.LoadReader("GetCUBINSize", "GetCUBIN")),
      m_ptx(m_library.LoadReader("GetPTXSize", "GetPTX")),
      m_archs(ListArchs())
{
}

std::string Nvrtc::Describe(const CompileRequest& request) const
{
    return m_library.Describe(ListOptions(request));
}

std::string Nvrtc::Compile(const CompileRequest& request) const
{
    const RtcProgramReader& output = SupportsArch(request.arch) ? m_cubin : m_ptx;
    return m_library.Compile(request.source, ListOptions(request), output);
}

std::vector<int> Nvrtc::ListArchs() const
{
    int count = 0;
    m_library.Call("GetNumSupportedArchs", &count);
    std::vector<int> archs(count);
    m_library.Call("GetSupportedArchs", archs.data());
    return archs;
}

bool Nvrtc::SupportsArch(const std::string& arch) const
{
    return std::find(m_archs.begin(), m_archs.end(), ParseArch(arch)) != m_archs.end();
}

int Nvrtc::FindNewestArchBelow(const std::string& arch) const
{
    const int limit = ParseArch(arch);
    int newest = 0;
    for (const int supported : m_archs)
    {
        if (supported < limit)
            newest = std::max(newest, supported);
    }

    if (newest == 0)
        throw UnsupportedError(
            "This NVRTC can't compile for {}, it only supports newer GPUs", arch
        );
    return newest;
}

std::vector<std::string> Nvrtc::ListOptions(const CompileRequest& request) const
{
    const std::string& arch = request.arch;
    const std::string target =
        SupportsArch(arch) ? arch : "compute_" + std::to_string(FindNewestArchBelow(arch));
    std::vector<std::string> options = {
        "-std=c++17", "-w", "-fmad=false", "--gpu-architecture=" + target
    };
    if (request.max_registers != unlimited_registers)
        options.push_back("--maxrregcount=" + std::to_string(request.max_registers));
    return options;
}

}  // namespace chrono_compute
