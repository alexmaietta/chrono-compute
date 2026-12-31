// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/device/Mailbox.h"

#include <algorithm>
#include <deque>
#include <mutex>
#include <optional>
#include <utility>
#include <vector>

#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Event.h"

namespace chrono_compute {

struct MailboxSlot {
    std::optional<Event> written;
    std::optional<Event> read;
};

struct MailboxState {
    MailboxState(Device mailbox_device, int slot_count);

    bool IsPinned(int slot) const;
    bool IsPublished(int slot) const;
    int ChooseWriteSlot();
    void PromoteNewestWritten();

    Device device;
    std::mutex mutex;
    std::vector<MailboxSlot> slots;
    std::deque<int> published;
    std::optional<int> latest;
    std::optional<int> writing;
    std::optional<int> reading;
};

MailboxState::MailboxState(Device mailbox_device, int slot_count)
    : device(std::move(mailbox_device)),
      slots(static_cast<size_t>(slot_count))
{
}

bool MailboxState::IsPinned(int slot) const
{
    return slot == latest || slot == reading;
}

bool MailboxState::IsPublished(int slot) const
{
    return std::find(published.begin(), published.end(), slot) != published.end();
}

int MailboxState::ChooseWriteSlot()
{
    for (int slot = 0; slot < static_cast<int>(slots.size()); ++slot)
    {
        if (!IsPinned(slot) && !IsPublished(slot))
            return slot;
    }

    const auto is_unpinned = [&](int slot) { return !IsPinned(slot); };
    const auto oldest = std::find_if(published.begin(), published.end(), is_unpinned);
    const int slot = *oldest;
    published.erase(oldest);
    return slot;
}

void MailboxState::PromoteNewestWritten()
{
    const auto is_written = [&](int slot) { return slots[slot].written->IsComplete(); };
    const auto newest = std::find_if(published.rbegin(), published.rend(), is_written);
    if (newest == published.rend())
        return;

    latest = *newest;
    published.erase(published.begin(), newest.base());
}

Mailbox::Mailbox(const Device& device, int slot_count)
{
    constexpr int smallest_slot_count = 3;
    if (slot_count < smallest_slot_count)
        throw ArgumentError(
            "A mailbox needs at least {} slots so writing never waits for reading, not {}",
            smallest_slot_count,
            slot_count
        );

    m_state = std::make_shared<MailboxState>(device, slot_count);
}

const Device& Mailbox::GetDevice() const
{
    return m_state->device;
}

int Mailbox::GetSlotCount() const
{
    return static_cast<int>(m_state->slots.size());
}

int Mailbox::BeginWrite(const Stream& stream) const
{
    RequireSameDevice(m_state->device, stream.GetDevice());

    const std::lock_guard<std::mutex> lock(m_state->mutex);
    if (m_state->writing)
        throw ArgumentError("Writing a mailbox slot needs the previous write to end first");

    const int slot = m_state->ChooseWriteSlot();
    const std::optional<Event>& read = m_state->slots[slot].read;
    if (read)
        stream.WaitEvent(*read);

    m_state->writing = slot;
    return slot;
}

void Mailbox::EndWrite(const Stream& stream) const
{
    RequireSameDevice(m_state->device, stream.GetDevice());

    const std::lock_guard<std::mutex> lock(m_state->mutex);
    if (!m_state->writing)
        throw ArgumentError("Ending a mailbox write needs a write to have begun");

    const int slot = *m_state->writing;
    m_state->slots[slot].written = stream.RecordEvent();
    m_state->published.push_back(slot);
    m_state->writing.reset();
}

std::optional<int> Mailbox::BeginRead(const Stream& stream) const
{
    RequireSameDevice(m_state->device, stream.GetDevice());

    const std::lock_guard<std::mutex> lock(m_state->mutex);
    if (m_state->reading)
        throw ArgumentError("Reading a mailbox slot needs the previous read to end first");

    m_state->PromoteNewestWritten();
    if (!m_state->latest)
        return std::nullopt;

    const int slot = *m_state->latest;
    stream.WaitEvent(*m_state->slots[slot].written);
    m_state->reading = slot;
    return slot;
}

void Mailbox::EndRead(const Stream& stream) const
{
    RequireSameDevice(m_state->device, stream.GetDevice());

    const std::lock_guard<std::mutex> lock(m_state->mutex);
    if (!m_state->reading)
        throw ArgumentError("Ending a mailbox read needs a read to have begun");

    m_state->slots[*m_state->reading].read = stream.RecordEvent();
    m_state->reading.reset();
}

}  // namespace chrono_compute
