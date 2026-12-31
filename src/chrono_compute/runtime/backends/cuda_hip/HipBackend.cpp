// SPDX-License-Identifier: BSD-3-Clause

#include "chrono_compute/runtime/backends/cuda_hip/HipBackend.h"

#include <cstddef>
#include <memory>
#include <string>
#include <utility>
#include <vector>

#include "chrono_compute/runtime/backends/cuda_hip/Hiprtc.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/core/LibrarySearch.h"
#include "chrono_compute/runtime/core/Logger.h"

namespace chrono_compute {

namespace {

struct HipProperties {
    char name[256];
    char identifiers[28];
    size_t total_memory;
    int limits[72];
    int pci_bus;
    int pci_device;
    int pci_domain;
    int more_limits[141];
    char arch[256];
    int amd_features[14];
};

static_assert(offsetof(HipProperties, total_memory) == 288, "hipDeviceProp_tR0600 layout");
static_assert(offsetof(HipProperties, pci_bus) == 584, "hipDeviceProp_tR0600 layout");
static_assert(offsetof(HipProperties, arch) == 1160, "hipDeviceProp_tR0600 layout");
static_assert(sizeof(HipProperties) == 1472, "hipDeviceProp_tR0600 has 1472 bytes");

struct HipDeviceApi {
    DriverFunction<unsigned> initialize;
    DriverFunction<int*> get_version;
    DriverFunction<int*> get_count;
    DriverFunction<HipProperties*, int> get_properties;
};

const DriverCompiler& GetHiprtc()
{
    static const Hiprtc compiler;
    return compiler;
}

LibrarySearch SearchHip()
{
    LibrarySearch search("amdhip64");
    search.AddOverride("CHRONO_COMPUTE_HIP_PATH");
    search.AddLoaded();
    search.AddRoot("ROCM_PATH");
    search.AddRoot("HIP_PATH");
    search.AddSystem({10, 7, 6});
    search.AddDirectory("/opt/rocm/lib");
    return search;
}

DriverImportApi LoadImportApi(const Library& library)
{
    DriverImportApi api;
    api.import_memory.Load(library, "hipImportExternalMemory");
    api.map_memory.Load(library, "hipExternalMemoryGetMappedBuffer");
    api.destroy_import.Load(library, "hipDestroyExternalMemory");
    api.handle_owner = HandleOwner::Caller;
    return api;
}

DriverCounterApi LoadCounterApi(const Library& library)
{
    DriverCounterApi api;
    api.wait_value.emplace<DriverMaskedWaitValue>().Load(library, "hipStreamWaitValue64");
    api.launch_host_function.Load(library, "hipLaunchHostFunc");
    return api;
}

DriverApi LoadDriverApi(const Library& library)
{
    DriverApi api;
    api.get_error_text.Load(library, "hipDrvGetErrorString");
    api.retain_context.Load(library, "hipDevicePrimaryCtxRetain");
    api.release_context.Load(library, "hipDevicePrimaryCtxRelease");
    api.get_context.Load(library, "hipCtxGetCurrent");
    api.set_context.Load(library, "hipCtxSetCurrent");
    api.synchronize.Load(library, "hipDeviceSynchronize");

    api.get_memory.Load(library, "hipMemGetInfo");
    api.get_pool.Load(library, "hipDeviceGetDefaultMemPool");
    api.set_pool_attribute.Load(library, "hipMemPoolSetAttribute");
    api.allocate.Load(library, "hipMalloc");
    api.free.Load(library, "hipFree");
    api.allocate_pooled.Load(library, "hipMallocAsync");
    api.free_pooled.Load(library, "hipFreeAsync");
    api.allocate_host.Load(library, "hipHostMalloc");
    api.free_host.Load(library, "hipHostFree");

    api.copy_to_device.Load(library, "hipMemcpyHtoDAsync");
    api.copy_to_host.Load(library, "hipMemcpyDtoHAsync");
    api.copy_memory.Load(library, "hipMemcpyDtoDAsync");
    api.fill_memory.Load(library, "hipMemsetD8Async");

    api.get_priority_range.Load(library, "hipDeviceGetStreamPriorityRange");
    api.create_stream.Load(library, "hipStreamCreateWithPriority");
    api.get_stream_priority.Load(library, "hipStreamGetPriority");
    api.destroy_stream.Load(library, "hipStreamDestroy");
    api.synchronize_stream.Load(library, "hipStreamSynchronize");
    api.wait_event.Load(library, "hipStreamWaitEvent");

    api.create_event.Load(library, "hipEventCreateWithFlags");
    api.destroy_event.Load(library, "hipEventDestroy");
    api.record_event.Load(library, "hipEventRecord");
    api.synchronize_event.Load(library, "hipEventSynchronize");
    api.query_event.Load(library, "hipEventQuery");
    api.get_elapsed_time.Load(library, "hipEventElapsedTime");

    api.load_module.Load(library, "hipModuleLoadData");
    api.unload_module.Load(library, "hipModuleUnload");
    api.get_function.Load(library, "hipModuleGetFunction");
    api.get_global.Load(library, "hipModuleGetGlobal");
    api.launch_kernel.Load(library, "hipModuleLaunchKernel");

    api.begin_capture.Load(library, "hipStreamBeginCapture");
    api.end_capture.Load(library, "hipStreamEndCapture");
    api.instantiate_graph.Load(library, "hipGraphInstantiateWithFlags");
    api.launch_graph.Load(library, "hipGraphLaunch");
    api.destroy_graph_instance.Load(library, "hipGraphExecDestroy");
    api.destroy_graph.Load(library, "hipGraphDestroy");
    api.imports = LoadImportApi(library);
    api.counters = LoadCounterApi(library);
    return api;
}

HipDeviceApi LoadDeviceApi(const Library& library)
{
    HipDeviceApi api;
    api.initialize.Load(library, "hipInit");
    api.get_version.Load(library, "hipRuntimeGetVersion");
    api.get_count.Load(library, "hipGetDeviceCount");
    api.get_properties.Load(library, "hipGetDevicePropertiesR0600");
    return api;
}

void RequireSupportedVersion(const DriverApi& driver, const HipDeviceApi& api)
{
    constexpr int oldest_version = 60400000;
    int version = 0;
    driver.Call(api.get_version, &version);
    if (version < oldest_version)
        throw DriverError("HIP version {} is older than {}", version, oldest_version);
}

DriverDeviceDesc DescribeDevice(const DriverApi& driver, const HipDeviceApi& api, int ordinal)
{
    HipProperties properties = {};
    driver.Call(api.get_properties, &properties, ordinal);

    DeviceInfo info = {};
    info.name = properties.name;
    info.total_memory = properties.total_memory;
    info.pci_address = {
        static_cast<uint32_t>(properties.pci_domain),
        static_cast<uint32_t>(properties.pci_bus),
        static_cast<uint32_t>(properties.pci_device)
    };
    info.has_64_bit_compare_exchange = true;
    info.shares_memory = true;
    info.backend_kind = BackendKind::Hip;

    const std::string alias = "hip:" + std::to_string(ordinal);
    return {{ordinal, ordinal, alias, properties.arch}, std::move(info)};
}

DriverBackend LoadHipBackend()
{
    try
    {
        const std::shared_ptr<const Library> library(new Library(SearchHip().Open()));
        const DriverApi driver = LoadDriverApi(*library);
        const HipDeviceApi api = LoadDeviceApi(*library);
        driver.Call(api.initialize, 0u);
        RequireSupportedVersion(driver, api);

        int count = 0;
        driver.Call(api.get_count, &count);
        std::vector<DriverDeviceDesc> devices;
        for (int ordinal = 0; ordinal < count; ++ordinal)
            devices.push_back(DescribeDevice(driver, api, ordinal));

        auto vendor =
            std::make_shared<const DriverVendor>(DriverVendor{library, driver, GetHiprtc});
        return DriverBackend(std::move(vendor), std::move(devices));
    }
    catch (const Error& error)
    {
        LogDebug("HIP is not available, {}", error.what());
        return DriverBackend();
    }
}

}  // namespace

const DriverBackend& GetHipBackend()
{
    static const DriverBackend backend = LoadHipBackend();
    return backend;
}

}  // namespace chrono_compute
