// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <memory>
#include <string>

#include "chrono_compute/runtime/backends/KernelCode.h"
#include "chrono_compute/runtime/core/Library.h"
#include "chrono_compute/runtime/core/TemporaryFolder.h"

namespace chrono_compute {

class CpuImage {
  public:
    explicit CpuImage(const std::string& bytes);

    const Library& GetLibrary() const;

  private:
    TemporaryFolder m_folder;
    Library m_library;
};

class CpuModule {
  public:
    explicit CpuModule(const KernelCode& code);

    CpuGroupRunner GetRunner() const;

  private:
    std::unique_ptr<const CpuImage> m_image;
    CpuGroupRunner m_runner;
};

}  // namespace chrono_compute
