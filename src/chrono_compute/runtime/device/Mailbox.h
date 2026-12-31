// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <memory>
#include <optional>

#include "chrono_compute/runtime/device/Device.h"
#include "chrono_compute/runtime/device/Stream.h"

namespace chrono_compute {

struct MailboxState;

class Mailbox {
  public:
    Mailbox(const Device& device, int slot_count);

    const Device& GetDevice() const;
    int GetSlotCount() const;

    int BeginWrite(const Stream& stream) const;
    void EndWrite(const Stream& stream) const;
    std::optional<int> BeginRead(const Stream& stream) const;
    void EndRead(const Stream& stream) const;

  private:
    std::shared_ptr<MailboxState> m_state;
};

}  // namespace chrono_compute
