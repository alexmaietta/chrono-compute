// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/cuda_hip/CudaBackend.h"

#include <utility>

#include "chrono_compute/runtime/backends/cuda_hip/Nvrtc.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/core/Logger.h"

namespace chrono_compute {

namespace {

struct CudaDeviceApi {
    DriverFunction<unsigned> initialize;
    DriverFunction<int*> get_count;
    DriverFunction<int*, int> get_device;
    DriverFunction<char*, int, int> get_name;
    DriverFunction<int*, int, int> get_attribute;
    DriverFunction<size_t*, int> get_total_memory;
};

const DriverCompiler& GetNvrtc()
{
    static const Nvrtc compiler;
    return compiler;
}

#if defined(_WIN32)
constexpr HandleOwner imported_handle_owner = HandleOwner::Caller;
#else
constexpr HandleOwner imported_handle_owner = HandleOwner::Driver;
#endif

DriverImportApi LoadImportApi(const Library& library)
{
    DriverImportApi api;
    api.import_memory.Load(library, "cuImportExternalMemory");
    api.map_memory.Load(library, "cuExternalMemoryGetMappedBuffer");
    api.destroy_import.Load(library, "cuDestroyExternalMemory");
    api.handle_owner = imported_handle_owner;
    return api;
}

DriverSemaphoreApi LoadSemaphoreApi(const Library& library)
{
    DriverSemaphoreApi api;
    api.import_semaphore.Load(library, "cuImportExternalSemaphore");
    api.wait_semaphores.Load(library, "cuWaitExternalSemaphoresAsync");
    api.signal_semaphores.Load(library, "cuSignalExternalSemaphoresAsync");
    api.destroy_semaphore.Load(library, "cuDestroyExternalSemaphore");
    api.handle_owner = imported_handle_owner;
    return api;
}

DriverCounterApi LoadCounterApi(const Library& library)
{
    DriverCounterApi api;
    api.wait_value.emplace<DriverWaitValue>().Load(library, "cuStreamWaitValue64_v2");
    api.launch_host_function.Load(library, "cuLaunchHostFunc");
    return api;
}

DriverTextureApi LoadTextureApi(const Library& library)
{
    DriverTextureApi api;
    api.create_levels.Load(library, "cuMipmappedArrayCreate");
    api.destroy_levels.Load(library, "cuMipmappedArrayDestroy");
    api.get_level.Load(library, "cuMipmappedArrayGetLevel");
    api.create_texture.Load(library, "cuTexObjectCreate");
    api.destroy_texture.Load(library, "cuTexObjectDestroy");
    api.create_surface.Load(library, "cuSurfObjectCreate");
    api.destroy_surface.Load(library, "cuSurfObjectDestroy");
    api.copy_box.Load(library, "cuMemcpy3DAsync_v2");
    return api;
}

DriverLimitApi LoadLimitApi(const Library& library)
{
    DriverLimitApi api;
    api.get_limit.Load(library, "cuCtxGetLimit");
    api.set_limit.Load(library, "cuCtxSetLimit");
    return api;
}

DriverApi LoadDriverApi(const Library& library)
{
    DriverApi api;
    api.get_error_text.Load(library, "cuGetErrorString");
    api.retain_context.Load(library, "cuDevicePrimaryCtxRetain");
    api.release_context.Load(library, "cuDevicePrimaryCtxRelease_v2");
    api.get_context.Load(library, "cuCtxGetCurrent");
    api.set_context.Load(library, "cuCtxSetCurrent");
    api.synchronize.Load(library, "cuCtxSynchronize");
    if (library.HasSymbol("cuCtxRecordEvent"))
        api.record_context.emplace().Load(library, "cuCtxRecordEvent");

    api.get_memory.Load(library, "cuMemGetInfo_v2");
    api.get_pool.Load(library, "cuDeviceGetDefaultMemPool");
    api.set_pool_attribute.Load(library, "cuMemPoolSetAttribute");
    api.allocate.Load(library, "cuMemAlloc_v2");
    api.free.Load(library, "cuMemFree_v2");
    api.allocate_pooled.Load(library, "cuMemAllocAsync");
    api.free_pooled.Load(library, "cuMemFreeAsync");
    api.allocate_host.Load(library, "cuMemHostAlloc");
    api.free_host.Load(library, "cuMemFreeHost");

    api.copy_to_device.Load(library, "cuMemcpyHtoDAsync_v2");
    api.copy_to_host.Load(library, "cuMemcpyDtoHAsync_v2");
    api.copy_memory.Load(library, "cuMemcpyAsync");
    api.fill_memory.Load(library, "cuMemsetD8Async");

    api.get_priority_range.Load(library, "cuCtxGetStreamPriorityRange");
    api.create_stream.Load(library, "cuStreamCreateWithPriority");
    api.get_stream_priority.Load(library, "cuStreamGetPriority");
    api.destroy_stream.Load(library, "cuStreamDestroy_v2");
    api.synchronize_stream.Load(library, "cuStreamSynchronize");
    api.wait_event.Load(library, "cuStreamWaitEvent");

    api.create_event.Load(library, "cuEventCreate");
    api.destroy_event.Load(library, "cuEventDestroy_v2");
    api.record_event.Load(library, "cuEventRecord");
    api.synchronize_event.Load(library, "cuEventSynchronize");
    api.query_event.Load(library, "cuEventQuery");
    api.get_elapsed_time.Load(library, "cuEventElapsedTime");

    api.load_module.Load(library, "cuModuleLoadData");
    api.unload_module.Load(library, "cuModuleUnload");
    api.get_function.Load(library, "cuModuleGetFunction");
    api.get_global.Load(library, "cuModuleGetGlobal_v2");
    api.launch_kernel.Load(library, "cuLaunchKernel");

    api.begin_capture.Load(library, "cuStreamBeginCapture_v2");
    api.end_capture.Load(library, "cuStreamEndCapture");
    api.instantiate_graph.Load(library, "cuGraphInstantiateWithFlags");
    api.launch_graph.Load(library, "cuGraphLaunch");
    api.destroy_graph_instance.Load(library, "cuGraphExecDestroy");
    api.destroy_graph.Load(library, "cuGraphDestroy");
    api.limits = LoadLimitApi(library);
    api.imports = LoadImportApi(library);
    api.semaphores = LoadSemaphoreApi(library);
    if (library.HasSymbol("cuStreamWaitValue64_v2"))
        api.counters = LoadCounterApi(library);
    api.textures = LoadTextureApi(library);
    return api;
}

std::optional<DriverDynamicGraphApi> LoadDynamicGraphApi(
    const Library& library,
    const DriverApi& driver
)
{
    constexpr int first_version_with_dynamic_graphs = 12040;
    DriverFunction<int*> get_version;
    get_version.Load(library, "cuDriverGetVersion");
    int version = 0;
    driver.Call(get_version, &version);
    if (version < first_version_with_dynamic_graphs)
        return std::nullopt;

    DriverDynamicGraphApi api;
    api.create_handle.Load(library, "cuGraphConditionalHandleCreate");
    api.get_capture.Load(library, "cuStreamGetCaptureInfo_v3");
    api.add_node.Load(library, "cuGraphAddNode_v2");
    api.set_nodes.Load(library, "cuStreamUpdateCaptureDependencies_v2");
    api.begin_body.Load(library, "cuStreamBeginCaptureToGraph");
    api.launch_configured.Load(library, "cuLaunchKernelEx");
    api.set_launch.Load(library, "cuGraphKernelNodeSetParams_v2");
    api.upload_graph.Load(library, "cuGraphUpload");
    return api;
}

CudaDeviceApi LoadDeviceApi(const Library& library)
{
    CudaDeviceApi api;
    api.initialize.Load(library, "cuInit");
    api.get_count.Load(library, "cuDeviceGetCount");
    api.get_device.Load(library, "cuDeviceGet");
    api.get_name.Load(library, "cuDeviceGetName");
    api.get_attribute.Load(library, "cuDeviceGetAttribute");
    api.get_total_memory.Load(library, "cuDeviceTotalMem_v2");
    return api;
}

PciAddress ReadPciAddress(const DriverApi& driver, const CudaDeviceApi& api, int device)
{
    constexpr int bus_attribute = 33;
    constexpr int device_attribute = 34;
    constexpr int domain_attribute = 50;

    int domain = 0;
    int bus = 0;
    int slot = 0;
    driver.Call(api.get_attribute, &domain, domain_attribute, device);
    driver.Call(api.get_attribute, &bus, bus_attribute, device);
    driver.Call(api.get_attribute, &slot, device_attribute, device);
    return {static_cast<uint32_t>(domain), static_cast<uint32_t>(bus), static_cast<uint32_t>(slot)};
}

DriverDeviceDesc DescribeDevice(const DriverApi& driver, const CudaDeviceApi& api, int ordinal)
{
    constexpr int capability_major_attribute = 75;
    constexpr int capability_minor_attribute = 76;
    constexpr std::array<int, 3> max_grid_dim_attributes = {5, 6, 7};
    constexpr int name_capacity = 256;

    int device = 0;
    int major = 0;
    int minor = 0;
    char name[name_capacity] = {};
    DeviceInfo info = {};
    driver.Call(api.get_device, &device, ordinal);
    driver.Call(api.get_attribute, &major, capability_major_attribute, device);
    driver.Call(api.get_attribute, &minor, capability_minor_attribute, device);
    driver.Call(api.get_name, name, name_capacity, device);
    driver.Call(api.get_total_memory, &info.total_memory, device);
    info.pci_address = ReadPciAddress(driver, api, device);
    info.name = name;
    info.has_texture_hardware = true;
    info.has_64_bit_compare_exchange = true;
    info.shares_memory = true;
    info.backend_kind = BackendKind::Cuda;
    for (size_t axis = 0; axis < info.largest_group_count.size(); ++axis)
    {
        int largest = 0;
        driver.Call(api.get_attribute, &largest, max_grid_dim_attributes[axis], device);
        info.largest_group_count[axis] = static_cast<uint32_t>(largest);
    }

    const std::string alias = "cuda:" + std::to_string(ordinal);
    const std::string arch = "sm_" + std::to_string(major) + std::to_string(minor);
    return {{ordinal, device, alias, arch}, std::move(info)};
}

DriverBackend LoadCudaBackend()
{
#if defined(_WIN32)
    const char* const driver_library = "nvcuda.dll";
#else
    const char* const driver_library = "libcuda.so.1";
#endif

    try
    {
        const auto library = std::make_shared<const Library>(driver_library);
        DriverApi driver = LoadDriverApi(*library);
        const CudaDeviceApi api = LoadDeviceApi(*library);
        driver.Call(api.initialize, 0u);
        driver.dynamic_graphs = LoadDynamicGraphApi(*library, driver);

        int count = 0;
        driver.Call(api.get_count, &count);
        std::vector<DriverDeviceDesc> devices;
        for (int ordinal = 0; ordinal < count; ++ordinal)
            devices.push_back(DescribeDevice(driver, api, ordinal));

        auto vendor = std::make_shared<const DriverVendor>(DriverVendor{library, driver, GetNvrtc});
        return DriverBackend(std::move(vendor), std::move(devices));
    }
    catch (const DriverError& error)
    {
        LogDebug("CUDA is not available, {}", error.what());
        return DriverBackend();
    }
}

}  // namespace

const DriverBackend& GetCudaBackend()
{
    static const DriverBackend backend = LoadCudaBackend();
    return backend;
}

}  // namespace chrono_compute
