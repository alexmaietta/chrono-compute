// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <cstdint>
#include <memory>
#include <optional>
#include <vector>

#include "chrono_compute/runtime/backends/IDevice.h"
#include "chrono_compute/runtime/device/InternalMemory.h"
#include "chrono_compute/runtime/device/StagingRing.h"

namespace chrono_compute {

class HostTransfers {
  public:
    explicit HostTransfers(std::shared_ptr<InternalMemory> memory);

    const IBuffer& GetUploads() const;
    IBuffer& GetReadBack() const;

    std::optional<size_t> StageUpload(const void* data, size_t size, uint64_t release_value);
    void ReleaseUploads(uint64_t completed_value);
    std::shared_ptr<IBuffer> TakeStagedRead(size_t size);

  private:
    std::shared_ptr<InternalMemory> m_memory;
    StagingRing m_uploads;
    std::shared_ptr<IBuffer> m_read_back;
    std::vector<std::shared_ptr<IBuffer>> m_staged_reads;
};

}  // namespace chrono_compute
