// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/device/InternalMemory.h"

namespace chrono_compute {

InternalMemory::InternalMemory(IDevice& device)
    : m_device(device),
      m_ledger(std::make_shared<MemoryLedger>())
{
}

std::shared_ptr<IBuffer> InternalMemory::CreateBuffer(
    const std::string& label,
    const BufferDesc& desc
)
{
    std::unique_ptr<IBuffer> buffer = m_device.CreateBuffer(desc);
    const auto release = [record = m_ledger->Record(label, desc.size)](IBuffer* unused) {
        delete unused;
    };
    return {buffer.release(), release};
}

MemoryReport InternalMemory::Report() const
{
    return m_ledger->Report();
}

}  // namespace chrono_compute
