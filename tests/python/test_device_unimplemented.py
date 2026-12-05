# SPDX-License-Identifier: BSD-3-Clause
from collections.abc import Callable

import pytest

from chrono_compute import device, util
from chrono_compute.device import cuda, hip, metal, vulkan

BYTES = 16


def create_cpu_device() -> device.Device:
    desc = device.DeviceDesc()
    desc.backend = device.Backend.CPU
    return device.Device.create(desc)


def expect_unimplemented(call: Callable[[], object], name: str) -> None:
    with pytest.raises(util.UnsupportedError, match=f"^{name} isn't implemented yet$"):
        call()


def test_backends_without_an_implementation_list_no_adapters() -> None:
    for backend in (device.Backend.CUDA, device.Backend.HIP, device.Backend.METAL):
        assert backend in device.list_backends()
        assert device.enumerate_adapters(backend) == []
    assert device.backend_name(device.Backend.METAL) == "metal"


def test_formats_describe_their_blocks() -> None:
    bc7 = device.describe_format(device.Format.BC7_SRGB)

    assert (bc7.block_width, bc7.block_height, bc7.bytes_per_block) == (4, 4, 16)
    assert bc7.srgb and bc7.compressed
    assert (
        device.describe_format(device.Format.RGBA16_FLOAT).encoding == device.FormatEncoding.FLOAT
    )
    assert device.format_name(device.Format.ASTC10X6_UNORM) == "Astc10x6Unorm"


def test_texture_usages_combine_as_flags() -> None:
    usage = device.TextureUsage.SAMPLED | device.TextureUsage.STORAGE

    assert device.TextureUsage.STORAGE in usage
    assert device.TextureUsage.COPY_SOURCE not in usage
    assert not create_cpu_device().supports(device.Format.RGBA8_UNORM, usage)
    assert create_cpu_device().adapter.limits.max_texture_size_2d == 0


def test_device_adoption() -> None:
    desc = device.DeviceDesc()
    desc.adoption = vulkan.Adoption()

    expect_unimplemented(lambda: device.Device.create(desc), "device adoption")


def test_exportable_buffers() -> None:
    gpu = create_cpu_device()

    expect_unimplemented(
        lambda: gpu.create_buffer(device.BufferDesc(BYTES, exportable=True)), "exportable buffers"
    )
    expect_unimplemented(
        lambda: gpu.create_buffer(device.BufferDesc(BYTES)).export(), "Buffer::Export"
    )
    expect_unimplemented(lambda: gpu.import_buffer(device.ExportedMemory()), "Device::ImportBuffer")


def test_textures_samplers_and_timelines() -> None:
    gpu = create_cpu_device()

    expect_unimplemented(lambda: gpu.create_texture(device.TextureDesc()), "Device::CreateTexture")
    expect_unimplemented(
        lambda: gpu.import_texture(device.ExportedMemory(), device.TextureDesc()),
        "Device::ImportTexture",
    )
    expect_unimplemented(lambda: gpu.create_sampler(device.SamplerDesc()), "Device::CreateSampler")
    expect_unimplemented(lambda: gpu.create_timeline(), "Device::CreateTimeline")
    expect_unimplemented(
        lambda: gpu.import_timeline(device.ExportedTimeline()), "Device::ImportTimeline"
    )


def test_queue_options_and_streams() -> None:
    gpu = create_cpu_device()
    queue = gpu.get_queue()
    marked = queue.mark()

    assert gpu.create_queue(device.QueueDesc(device.QueueKind.COPY)).kind == device.QueueKind.COPY
    expect_unimplemented(
        lambda: gpu.create_queue(
            device.QueueDesc(device.QueueKind.COMPUTE, device.QueuePriority.HIGH)
        ),
        "queue priorities",
    )
    expect_unimplemented(
        lambda: gpu.create_queue(device.QueueDesc(device.QueueKind.COMPUTE, timing=True)),
        "queue timing",
    )
    expect_unimplemented(lambda: gpu.adopt_stream(0), "Device::AdoptStream")
    expect_unimplemented(queue.native_stream, "CommandQueue::NativeStream")
    expect_unimplemented(lambda: queue.follow_stream(0), "CommandQueue::FollowStream")
    expect_unimplemented(lambda: queue.make_stream_wait(marked, 0), "CommandQueue::MakeStreamWait")
    expect_unimplemented(lambda: queue.gpu_time(marked), "CommandQueue::GpuTime")
    expect_unimplemented(gpu.memory_budget, "Device::MemoryBudget")


def test_native_handles() -> None:
    gpu = create_cpu_device()
    buffer = gpu.create_buffer(device.BufferDesc(BYTES))

    expect_unimplemented(lambda: vulkan.get_handles(gpu), "vulkan::GetHandles")
    expect_unimplemented(lambda: vulkan.get_buffer_handle(buffer.all()), "vulkan::GetBufferHandle")
    expect_unimplemented(lambda: vulkan.describe_bindings(gpu), "vulkan::DescribeBindings")
    expect_unimplemented(
        lambda: vulkan.run_exclusive(gpu.get_queue(), lambda queue: None), "vulkan::RunExclusive"
    )
    expect_unimplemented(
        lambda: vulkan.import_image(gpu, 0, device.TextureDesc(), device.TextureHandoff()),
        "vulkan::ImportImage",
    )
    expect_unimplemented(lambda: vulkan.present(gpu.get_queue(), 0), "vulkan::Present")
    expect_unimplemented(lambda: cuda.get_context(gpu), "cuda::GetContext")
    expect_unimplemented(lambda: hip.get_context(gpu), "hip::GetContext")
    expect_unimplemented(lambda: metal.get_handles(gpu), "metal::GetHandles")
