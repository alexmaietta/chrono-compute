# SPDX-License-Identifier: BSD-3-Clause
import gc

import pytest

from chrono_compute import device, util

WORD = 4


def create_cpu_device() -> device.Device:
    desc = device.DeviceDesc()
    desc.backend = device.Backend.CPU
    return device.Device.create(desc)


def test_kernel_targets_are_named() -> None:
    assert [target.name for target in device.KernelTarget] == [
        "SPIRV",
        "CUDA",
        "HIP",
        "METAL",
        "CPU",
    ]


def test_determinism_levels_are_ordered() -> None:
    assert [level.value for level in device.Determinism] == [0, 1, 2]
    assert device.Determinism.CROSS_BACKEND.name == "CROSS_BACKEND"


def test_features_combine_like_sets() -> None:
    features = device.Features([device.Feature.HOST_MEMORY_ACCESS])

    assert features.has(device.Feature.HOST_MEMORY_ACCESS)
    assert features.without(features) == device.Features()
    assert features.has_all(device.Features())
    assert device.feature_name(device.Feature.HOST_MEMORY_ACCESS) == "HostMemoryAccess"
    assert device.feature_name(device.Feature.HOST_MEMORY_IMPORT) == "HostMemoryImport"


def test_cpu_runs_every_kernel_feature() -> None:
    gpu = create_cpu_device()

    kernel_features = [
        device.Feature.HOST_MEMORY_ACCESS,
        device.Feature.HOST_MEMORY_IMPORT,
        device.Feature.FLOAT64,
        device.Feature.INT64_ATOMICS,
        device.Feature.FLOAT_ATOMICS,
        device.Feature.DETERMINISTIC_FLOATS,
        device.Feature.DETERMINISTIC_DOUBLES,
        device.Feature.STORAGE8_BIT,
        device.Feature.STORAGE16_BIT,
    ]
    assert all(gpu.has(feature) for feature in kernel_features)
    assert device.feature_name(device.Feature.DETERMINISTIC_DOUBLES) == "DeterministicDoubles"
    assert device.feature_name(device.Feature.DETERMINISTIC_FLOATS) == "DeterministicFloats"
    assert device.feature_name(device.Feature.STORAGE8_BIT) == "Storage8Bit"


def test_cpu_adapter_is_listed() -> None:
    (adapter,) = device.enumerate_adapters(device.Backend.CPU)

    assert device.backend_name(adapter.backend) == "cpu"
    assert adapter.alias == "cpu"
    assert adapter.type == device.AdapterType.CPU
    assert adapter.address_space == device.AddressSpace.HOST
    assert adapter.limits.max_buffer_bytes == adapter.memory_bytes > 0


def test_every_compiled_backend_is_listed() -> None:
    backends = device.list_backends()

    assert device.Backend.CPU in backends
    assert all(adapter.backend in backends for adapter in device.enumerate_adapters())


def test_cpu_reports_group_and_wave_limits() -> None:
    limits = create_cpu_device().adapter.limits

    assert limits.max_group_threads == 1024
    assert limits.wave_sizes == [1]
    assert limits.max_param_bytes >= 128


def test_withheld_features_are_hidden() -> None:
    desc = device.DeviceDesc()
    desc.backend = device.Backend.CPU
    desc.withheld = device.Features([device.Feature.HOST_MEMORY_ACCESS])

    gpu_like = device.Device.create(desc)

    assert not gpu_like.has(device.Feature.HOST_MEMORY_ACCESS)
    assert create_cpu_device().has(device.Feature.HOST_MEMORY_ACCESS)


def test_get_shares_one_device_per_adapter() -> None:
    shared = device.Device.get(device.Backend.CPU)

    assert device.Device.get(device.Backend.CPU, shared.adapter.alias) is shared
    assert device.Device.get(device.Backend.CPU, shared.adapter.name) is shared


def test_queue_round_trips_bytes() -> None:
    gpu = create_cpu_device()
    queue = gpu.get_queue()
    buffer = gpu.create_buffer(device.BufferDesc(8, label="round trip"))

    queue.write(buffer.all(), b"chrono!!")

    assert bytes(queue.read_async(buffer.all()).bytes()) == b"chrono!!"
    assert buffer.label == "round trip"
    assert buffer.get_device() is gpu


def test_device_creates_buffers_holding_data() -> None:
    gpu = create_cpu_device()

    buffer = gpu.create_buffer(b"chrono!!", "held")

    assert bytes(gpu.get_queue().read_async(buffer.all()).bytes()) == b"chrono!!"
    assert buffer.label == "held"


def test_queue_fills_and_copies_ranges() -> None:
    gpu = create_cpu_device()
    queue = gpu.get_queue(device.QueueKind.COPY)
    source = gpu.create_buffer(device.BufferDesc(2 * WORD))
    destination = gpu.create_buffer(device.BufferDesc(2 * WORD))

    queue.fill(source.slice(0, WORD), 0x01010101)
    queue.fill(source.slice(WORD, WORD), 0x02020202)
    queue.copy(destination.all(), source.all())

    assert bytes(queue.read_async(destination.slice(WORD, WORD)).bytes()) == b"\x02" * WORD
    assert gpu.traffic().copied_bytes == 2 * WORD


def test_queue_captures_work_that_runs_on_each_launch() -> None:
    gpu = create_cpu_device()
    queue = gpu.get_queue()
    target = gpu.create_buffer(device.BufferDesc(WORD))

    graph = queue.capture(lambda recorder: recorder.fill(target.all(), 0x07070707))
    assert bytes(queue.read_async(target.all()).bytes()) == bytes(WORD)

    queue.launch(graph)
    assert bytes(queue.read_async(target.all()).bytes()) == b"\x07" * WORD
    assert graph.get_device() is gpu


def test_runtime_captures_work_on_the_current_queue() -> None:
    with device.ScopedDevice(create_cpu_device()):
        target = device.create_buffer(bytes(WORD))
        graph = device.capture(lambda: device.fill(target.all(), 0x03030303))

        device.launch(graph)
        assert device.read(target.all()) == b"\x03" * WORD


def test_captures_refuse_reads() -> None:
    gpu = create_cpu_device()
    target = gpu.create_buffer(device.BufferDesc(WORD))

    with pytest.raises(util.UnsupportedError):
        gpu.get_queue().capture(lambda recorder: recorder.read_async(target.all()))


def test_queue_reads_ranges_into_one_download() -> None:
    gpu = create_cpu_device()
    queue = gpu.get_queue()
    first = queue.upload(b"ab")
    second = queue.upload(b"cd")

    assert bytes(queue.read_async([first, second]).bytes()) == b"abcd"


def test_queue_reads_into_python_memory() -> None:
    gpu = create_cpu_device()
    queue = gpu.get_queue()
    destination = bytearray(WORD)

    queue.read_async(queue.upload(b"wxyz"), destination).wait()

    assert destination == b"wxyz"


def test_queue_rejects_unaligned_fills() -> None:
    queue = create_cpu_device().get_queue()

    with pytest.raises(util.Error):
        queue.fill(queue.scratch(WORD + 1), 0)


def test_oversized_buffers_are_out_of_memory() -> None:
    gpu = create_cpu_device()
    too_large = gpu.adapter.limits.max_buffer_bytes + 1

    with pytest.raises(util.OutOfMemoryError):
        gpu.create_buffer(device.BufferDesc(too_large))


def test_ranges_join_when_adjacent() -> None:
    buffer = create_cpu_device().create_buffer(device.BufferDesc(2 * WORD))
    front = buffer.slice(0, WORD)
    back = buffer.slice(WORD, WORD)

    assert front.precedes(back) and not back.precedes(front)
    assert front.join(back).bytes == 2 * WORD
    with pytest.raises(util.Error):
        back.join(front)


def test_borrowed_memory_is_shared_with_python() -> None:
    gpu = create_cpu_device()
    memory = bytearray(WORD)
    borrowed = gpu.borrow(memory, "borrowed")

    gpu.get_queue().fill(borrowed.all(), 0x07070707).wait()

    assert memory == b"\x07" * WORD
    assert borrowed.memory == device.MemoryType.SHARED
    assert gpu.memory_usage().allocations == 0


def test_small_buffers_share_reserved_memory() -> None:
    gpu = create_cpu_device()
    first = gpu.create_buffer(device.BufferDesc(WORD))
    reserved = gpu.memory_usage().reserved_bytes

    second = gpu.create_buffer(device.BufferDesc(WORD))

    assert reserved > 0
    assert gpu.memory_usage().reserved_bytes == reserved
    assert second.address != first.address


def test_borrowing_needs_writable_memory() -> None:
    with pytest.raises(BufferError):
        create_cpu_device().borrow(b"read only")


def test_host_views_write_through() -> None:
    gpu = create_cpu_device()
    buffer = gpu.create_buffer(device.BufferDesc(WORD, device.MemoryType.SHARED))

    buffer.host_view()[:] = b"view"

    assert bytes(gpu.get_queue().read_async(buffer.all()).bytes()) == b"view"


def test_operations_keep_their_device_alive() -> None:
    operation = create_cpu_device().get_queue().mark()
    gc.collect()

    operation.wait()

    assert operation.ready()
    assert operation.queue.completed() >= operation.value


def test_downloads_keep_their_bytes_alive() -> None:
    queue = create_cpu_device().get_queue()
    download = queue.read_async(queue.upload(b"kept"))
    view = download.bytes()
    del queue, download
    gc.collect()

    assert bytes(view) == b"kept"


def test_scoped_device_sets_the_current_device() -> None:
    gpu = create_cpu_device()

    with device.ScopedDevice(gpu):
        buffer = device.create_buffer(b"scoped")
        assert device.current_device() is gpu
        assert device.read(buffer.all()) == b"scoped"

    assert buffer.get_device() is gpu


def test_scoped_queue_sets_the_current_queue() -> None:
    gpu = create_cpu_device()
    copy_queue = gpu.get_queue(device.QueueKind.COPY)

    with device.ScopedDevice(gpu), device.ScopedQueue(copy_queue):
        device.fill(device.create_buffer(WORD).all(), 0).wait()
        assert device.current_queue() is copy_queue

    assert copy_queue.completed() == copy_queue.submitted() == 1


def test_runtime_borrows_on_the_current_device() -> None:
    gpu = create_cpu_device()
    memory = bytearray(WORD)

    with device.ScopedDevice(gpu):
        borrowed = device.borrow(memory)
        device.fill(borrowed.all(), 0x05050505).wait()

    assert borrowed.get_device() is gpu
    assert memory == b"\x05" * WORD


def test_runtime_runs_on_the_buffers_device() -> None:
    other = create_cpu_device()
    buffer = other.create_buffer(device.BufferDesc(WORD))

    with device.ScopedDevice(create_cpu_device()):
        assert device.fill(buffer.all(), 0).queue is other.get_queue()


def test_select_queue_prefers_the_current_queue_on_its_device() -> None:
    gpu = create_cpu_device()
    other = create_cpu_device()
    copies = gpu.get_queue(device.QueueKind.COPY)

    with device.ScopedQueue(copies):
        assert device.select_queue(gpu.create_buffer(device.BufferDesc(WORD)).all()) is copies
        assert device.select_queue(other.create_buffer(device.BufferDesc(WORD)).all()) is (
            other.get_queue()
        )


def test_scoped_queue_makes_its_device_current() -> None:
    other = create_cpu_device()

    with device.ScopedDevice(create_cpu_device()), device.ScopedQueue(other.create_queue()):
        assert device.current_device() is other


def test_runtime_operations_keep_their_queue_alive() -> None:
    with device.ScopedDevice(create_cpu_device()):
        operation = device.flush()
    gc.collect()

    operation.wait()

    assert operation.queue.completed() >= operation.value


def test_groups_cover_the_threads() -> None:
    groups = device.count_groups(device.Size3(64, 2), device.Threads(65, 3))

    assert (groups.x, groups.y, groups.z) == (2, 2, 1)
    assert device.count_groups(device.Size3(64), device.Groups(5)).x == 5


def test_buffer_addresses_follow_ranges() -> None:
    buffer = create_cpu_device().create_buffer(device.BufferDesc(2 * WORD))

    assert buffer.slice(WORD, WORD).address == buffer.address + WORD


def test_devices_carry_their_determinism() -> None:
    desc = device.DeviceDesc()
    desc.backend = device.Backend.CPU
    desc.determinism = device.Determinism.RUN_TO_RUN

    assert device.Device.create(desc).determinism == device.Determinism.RUN_TO_RUN
    assert create_cpu_device().determinism == device.Determinism.NONE
