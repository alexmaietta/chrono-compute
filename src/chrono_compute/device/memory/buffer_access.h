// SPDX-License-Identifier: BSD-3-Clause
#pragma once

#include <cstdint>
#include <memory>

#include "chrono_compute/device/memory/allocation.h"
#include "chrono_compute/device/memory/buffer.h"

namespace chrono_compute::device {

class BufferAccess {
  public:
    static Ref<Buffer> Create(Ref<Device> device, BufferDesc desc,
                              std::shared_ptr<const Allocation> storage, uint64_t storageOffset);
    static const std::shared_ptr<const Allocation>& Storage(const BufferRange& range);
    static Location Locate(const BufferRange& range);
};

} // namespace chrono_compute::device
