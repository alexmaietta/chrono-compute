// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/device/Readback.h"

#include <utility>

#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/DeviceState.h"

namespace chrono_compute {

Readback::Readback(std::shared_ptr<const ReadbackState> state)
    : m_state(std::move(state))
{
}

size_t Readback::GetSize() const
{
    return m_state->size;
}

bool Readback::IsComplete() const
{
    return m_state->mark.stream->HasReached(m_state->mark.value);
}

void Readback::Synchronize() const
{
    m_state->mark.stream->WaitFor(m_state->mark.value);
}

void Readback::Read(size_t offset, void* data, size_t size) const
{
    const bool fits = offset <= GetSize() && size <= GetSize() - offset;
    if (!fits)
        throw ArgumentError(
            "Reading {} bytes at offset {} overruns a readback of {}", size, offset, GetSize()
        );

    Synchronize();
    if (size > 0)
        m_state->staged->Read(offset, data, size);
}

}  // namespace chrono_compute
