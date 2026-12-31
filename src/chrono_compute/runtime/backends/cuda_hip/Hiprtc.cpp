// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/cuda_hip/Hiprtc.h"

#include <vector>

namespace chrono_compute {

namespace {

LibrarySearch SearchHiprtc()
{
    LibrarySearch search("hiprtc");
    search.AddOverride("CHRONO_COMPUTE_HIPRTC_PATH");
    search.AddLoaded();
    search.AddBesideLoaded("amdhip64");
    search.AddRoot("ROCM_PATH");
    search.AddRoot("HIP_PATH");
    search.AddSystem({10, 7, 6});
    search.AddDirectory("/opt/rocm/lib");
    return search;
}

std::vector<std::string> ListOptions(const std::string& arch)
{
    return {"-std=c++17",
            "-w",
            "-O3",
            "-ffp-contract=off",
            "-fno-slp-vectorize",
            "--offload-arch=" + arch};
}

}  // namespace

Hiprtc::Hiprtc()
    : m_library(SearchHiprtc(), "hiprtc"),
      m_code(m_library.LoadReader("GetCodeSize", "GetCode"))
{
}

std::string Hiprtc::Describe(const CompileRequest& request) const
{
    return m_library.Describe(ListOptions(request.arch));
}

std::string Hiprtc::Compile(const CompileRequest& request) const
{
    return m_library.Compile(request.source, ListOptions(request.arch), m_code);
}

}  // namespace chrono_compute
