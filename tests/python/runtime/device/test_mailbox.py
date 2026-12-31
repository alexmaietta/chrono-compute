# SPDX-License-Identifier: BSD-3-Clause
import pytest

import chrono_compute as cc


def test_reads_nothing_before_a_frame_is_written(device: cc.Device) -> None:
    mailbox = cc.Mailbox(device)

    assert mailbox.slot_count == 3
    assert mailbox.begin_read() is None


def test_reads_the_newest_finished_frame(device: cc.Device) -> None:
    mailbox = cc.Mailbox(device)
    frames = [cc.zeros(4, dtype=cc.int32, device=device) for _ in range(mailbox.slot_count)]
    writer = cc.Stream(device)
    reader = cc.Stream(device)

    for value in range(1, 5):
        slot = mailbox.begin_write(stream=writer)
        frames[slot].fill(value, stream=writer)
        mailbox.end_write(stream=writer)
    writer.synchronize()

    newest = mailbox.begin_read(stream=reader)
    assert newest is not None
    assert frames[newest].numpy(stream=reader).tolist() == [4, 4, 4, 4]
    mailbox.end_read(stream=reader)


def test_rejects_too_few_slots(device: cc.Device) -> None:
    with pytest.raises(cc.ArgumentError):
        cc.Mailbox(device, slot_count=2)
