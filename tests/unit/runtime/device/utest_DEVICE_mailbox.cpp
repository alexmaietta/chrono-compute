// SPDX-License-Identifier: BSD-3-Clause

#include <algorithm>
#include <cstdint>
#include <future>
#include <optional>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/device/Mailbox.h"
#include "support/DeviceTest.h"

using namespace chrono_compute;

namespace {

constexpr int slot_count = 3;
constexpr int32_t value_count = 1 << 18;

std::vector<Array<int32_t>> CreateFrames(const Device& device)
{
    std::vector<Array<int32_t>> frames;
    for (int slot = 0; slot < slot_count; ++slot)
        frames.push_back(Empty<int32_t>({value_count}, device));
    return frames;
}

void WriteFrame(
    const Mailbox& mailbox,
    std::vector<Array<int32_t>>& frames,
    int32_t value,
    const Stream& stream
)
{
    const int slot = mailbox.BeginWrite(stream);
    frames[slot].Fill(value, stream);
    mailbox.EndWrite(stream);
}

}  // namespace

using DEVICE_mailbox = DeviceTest;

TEST_F(DEVICE_mailbox, reads_nothing_before_a_frame_is_written)
{
    const Mailbox mailbox(GetDevice(), slot_count);

    EXPECT_EQ(mailbox.BeginRead(GetStream()), std::nullopt);
}

TEST_F(DEVICE_mailbox, reads_the_newest_finished_frame)
{
    const Mailbox mailbox(GetDevice(), slot_count);
    std::vector<Array<int32_t>> frames = CreateFrames(GetDevice());
    const Stream writer(GetDevice());
    const Stream reader(GetDevice());

    for (int32_t value = 1; value <= 4; ++value)
        WriteFrame(mailbox, frames, value, writer);
    writer.Synchronize();

    const std::optional<int> slot = mailbox.BeginRead(reader);
    ASSERT_TRUE(slot);
    EXPECT_EQ(frames[*slot].List(reader), std::vector<int32_t>(value_count, 4));
    mailbox.EndRead(reader);
}

TEST_F(DEVICE_mailbox, never_hands_the_writer_the_frame_being_read)
{
    const Mailbox mailbox(GetDevice(), slot_count);
    std::vector<Array<int32_t>> frames = CreateFrames(GetDevice());
    const Stream writer(GetDevice());
    WriteFrame(mailbox, frames, 1, writer);
    writer.Synchronize();

    const std::optional<int> read_slot = mailbox.BeginRead(GetStream());
    for (int frame = 0; frame < 2 * slot_count; ++frame)
    {
        EXPECT_NE(mailbox.BeginWrite(writer), read_slot);
        mailbox.EndWrite(writer);
    }
    mailbox.EndRead(GetStream());
}

TEST_F(DEVICE_mailbox, keeps_a_read_frame_intact_until_the_reading_work_is_done)
{
    const Mailbox mailbox(GetDevice(), slot_count);
    std::vector<Array<int32_t>> frames = CreateFrames(GetDevice());
    const Stream writer(GetDevice());
    const Stream reader(GetDevice());
    WriteFrame(mailbox, frames, 1, writer);
    writer.Synchronize();

    const std::optional<int> slot = mailbox.BeginRead(reader);
    const Array<int32_t> copy = Clone(frames[*slot], reader);
    mailbox.EndRead(reader);
    WriteFrame(mailbox, frames, 2, writer);
    writer.Synchronize();
    mailbox.BeginRead(reader);
    mailbox.EndRead(reader);
    for (int32_t value = 3; value < 3 + slot_count; ++value)
        WriteFrame(mailbox, frames, value, writer);

    EXPECT_EQ(copy.List(reader), std::vector<int32_t>(value_count, 1));
}

TEST_F(DEVICE_mailbox, rejects_unbalanced_calls_and_too_few_slots)
{
    const Mailbox mailbox(GetDevice(), slot_count);
    mailbox.BeginWrite(GetStream());

    EXPECT_THROW(mailbox.BeginWrite(GetStream()), ArgumentError);
    EXPECT_THROW(mailbox.EndRead(GetStream()), ArgumentError);
    EXPECT_THROW(Mailbox(GetDevice(), slot_count - 1), ArgumentError);
}

TEST_F(DEVICE_mailbox, hands_frames_from_a_writer_thread_to_a_reader_thread)
{
    constexpr int32_t last_value = 32;
    const Mailbox mailbox(GetDevice(), slot_count);
    std::vector<Array<int32_t>> frames = CreateFrames(GetDevice());

    const auto write_all = [&] {
        const Stream writer(GetDevice());
        for (int32_t value = 1; value <= last_value; ++value)
            WriteFrame(mailbox, frames, value, writer);
    };
    const auto read_until_last = [&] {
        const Stream reader(GetDevice());
        std::vector<int32_t> seen;
        while (seen.empty() || seen.back() != last_value)
        {
            const std::optional<int> slot = mailbox.BeginRead(reader);
            if (!slot)
                continue;
            const std::vector<int32_t> values = frames[*slot].List(reader);
            mailbox.EndRead(reader);

            const bool is_whole_frame =
                std::all_of(values.begin(), values.end(), [&](int32_t value) {
                    return value == values[0];
                });
            EXPECT_TRUE(is_whole_frame);
            seen.push_back(values[0]);
        }
        return seen;
    };

    std::future<void> writing = std::async(std::launch::async, write_all);
    std::future<std::vector<int32_t>> reading = std::async(std::launch::async, read_until_last);
    writing.get();
    const std::vector<int32_t> seen = reading.get();

    EXPECT_TRUE(std::is_sorted(seen.begin(), seen.end()));
    EXPECT_EQ(seen.back(), last_value);
}
