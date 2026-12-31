// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstddef>
#include <cstdint>
#include <optional>
#include <string>
#include <variant>

#include "chrono_compute/runtime/core/Library.h"
#include "chrono_compute/runtime/core/SharedHandle.h"

namespace chrono_compute {

template <typename... Parameters>
struct DriverFunction {
    void Load(const Library& library, const char* symbol)
    {
        name = symbol;
        call = library.GetFunction<int(Parameters...)>(symbol);
    }

    const char* name = nullptr;
    int (*call)(Parameters...) = nullptr;
};

union DriverSharedHandle {
    NativeSharedHandle native;
    struct {
        void* handle;
        const void* name;
    } win32;
};

struct DriverMemoryImport {
    int type;
    DriverSharedHandle handle;
    unsigned long long size;
    unsigned int flags;
    unsigned int reserved[16];
};

struct DriverMemoryMapping {
    unsigned long long offset;
    unsigned long long size;
    unsigned int flags;
    unsigned int reserved[16];
};

struct DriverSemaphoreImport {
    int type;
    DriverSharedHandle handle;
    unsigned int flags;
    unsigned int reserved[16];
};

static_assert(
    sizeof(DriverSemaphoreImport) == 96,
    "CUDA_EXTERNAL_SEMAPHORE_HANDLE_DESC has 96 bytes"
);

struct DriverSemaphoreValue {
    unsigned long long value;
    unsigned long long unused[3];
    unsigned int reserved_values[10];
    unsigned int flags;
    unsigned int reserved[16];
};

static_assert(
    sizeof(DriverSemaphoreValue) == 144,
    "CUDA_EXTERNAL_SEMAPHORE_WAIT_PARAMS has 144 bytes"
);

struct DriverArrayDesc {
    size_t width;
    size_t height;
    size_t depth;
    int format;
    unsigned channel_count;
    unsigned flags;
};

static_assert(sizeof(DriverArrayDesc) == 40, "CUDA_ARRAY3D_DESCRIPTOR has 40 bytes");

enum class DriverResourceKind : int { Array, MipmappedArray };

struct DriverResourceDesc {
    DriverResourceKind kind;
    void* array;
    int reserved[30];
    unsigned flags;
};

static_assert(sizeof(DriverResourceDesc) == 144, "CUDA_RESOURCE_DESC has 144 bytes");

struct DriverSamplerDesc {
    int address_modes[3];
    int filter_mode;
    unsigned flags;
    unsigned max_anisotropy;
    int mip_filter_mode;
    float mip_bias;
    float first_level;
    float last_level;
    float border_color[4];
    int reserved[12];
};

static_assert(sizeof(DriverSamplerDesc) == 104, "CUDA_TEXTURE_DESC has 104 bytes");

enum class DriverMemoryKind : int { Device = 2, Array = 3 };

struct DriverCopyEnd {
    size_t x_bytes;
    size_t y;
    size_t z;
    size_t level;
    DriverMemoryKind kind;
    const void* host;
    uint64_t address;
    void* array;
    void* reserved;
    size_t pitch;
    size_t row_count;
};

struct DriverBoxCopy {
    DriverCopyEnd source;
    DriverCopyEnd target;
    size_t row_bytes;
    size_t row_count;
    size_t slice_count;
};

static_assert(sizeof(DriverBoxCopy) == 200, "CUDA_MEMCPY3D has 200 bytes");

struct DriverLimitApi {
    DriverFunction<size_t*, int> get_limit;
    DriverFunction<int, size_t> set_limit;
};

enum class HandleOwner { Driver, Caller };

struct DriverImportApi {
    DriverFunction<void**, const DriverMemoryImport*> import_memory;
    DriverFunction<uint64_t*, void*, const DriverMemoryMapping*> map_memory;
    DriverFunction<void*> destroy_import;
    HandleOwner handle_owner;
};

struct DriverSemaphoreApi {
    DriverFunction<void**, const DriverSemaphoreImport*> import_semaphore;
    DriverFunction<void* const*, const DriverSemaphoreValue*, unsigned, void*> wait_semaphores;
    DriverFunction<void* const*, const DriverSemaphoreValue*, unsigned, void*> signal_semaphores;
    DriverFunction<void*> destroy_semaphore;
    HandleOwner handle_owner;
};

using DriverWaitValue = DriverFunction<void*, uint64_t, uint64_t, unsigned>;
using DriverMaskedWaitValue = DriverFunction<void*, uint64_t, uint64_t, unsigned, uint64_t>;

struct DriverCounterApi {
    std::variant<DriverWaitValue, DriverMaskedWaitValue> wait_value;
    DriverFunction<void*, void (*)(void*), void*> launch_host_function;
};

struct DriverTextureApi {
    DriverFunction<void**, const DriverArrayDesc*, unsigned> create_levels;
    DriverFunction<void*> destroy_levels;
    DriverFunction<void**, void*, unsigned> get_level;
    DriverFunction<uint64_t*, const DriverResourceDesc*, const DriverSamplerDesc*, const void*>
        create_texture;
    DriverFunction<uint64_t> destroy_texture;
    DriverFunction<uint64_t*, const DriverResourceDesc*> create_surface;
    DriverFunction<uint64_t> destroy_surface;
    DriverFunction<const DriverBoxCopy*, void*> copy_box;
};

struct DriverDynamicGraphApi {
    DriverFunction<unsigned long long*, void*, void*, unsigned, unsigned> create_handle;
    DriverFunction<void*, int*, unsigned long long*, void**, void* const**, const void**, size_t*>
        get_capture;
    DriverFunction<void**, void*, void* const*, const void*, size_t, void*> add_node;
    DriverFunction<void*, void**, const void*, size_t, unsigned> set_nodes;
    DriverFunction<void*, void*, void* const*, const void*, size_t, int> begin_body;
    DriverFunction<const void*, void*, void**, void**> launch_configured;
    DriverFunction<void*, const void*> set_launch;
    DriverFunction<void*, void*> upload_graph;
};

struct DriverApi {
    template <typename... Parameters, typename... Arguments>
    void Call(const DriverFunction<Parameters...>& function, Arguments... arguments) const
    {
        Check(function.call(arguments...), function.name);
    }

    void Check(int code, const char* call) const;
    void Warn(int code, const char* call, const std::string& alias) const noexcept;

    DriverFunction<int, const char**> get_error_text;
    DriverFunction<void**, int> retain_context;
    DriverFunction<int> release_context;
    DriverFunction<void**> get_context;
    DriverFunction<void*> set_context;
    DriverFunction<> synchronize;
    std::optional<DriverFunction<void*, void*>> record_context;

    DriverFunction<size_t*, size_t*> get_memory;
    DriverFunction<void**, int> get_pool;
    DriverFunction<void*, int, void*> set_pool_attribute;
    DriverFunction<uint64_t*, size_t> allocate;
    DriverFunction<uint64_t> free;
    DriverFunction<uint64_t*, size_t, void*> allocate_pooled;
    DriverFunction<uint64_t, void*> free_pooled;
    DriverFunction<void**, size_t, unsigned> allocate_host;
    DriverFunction<void*> free_host;

    DriverFunction<uint64_t, const void*, size_t, void*> copy_to_device;
    DriverFunction<void*, uint64_t, size_t, void*> copy_to_host;
    DriverFunction<uint64_t, uint64_t, size_t, void*> copy_memory;
    DriverFunction<uint64_t, unsigned char, size_t, void*> fill_memory;

    DriverFunction<int*, int*> get_priority_range;
    DriverFunction<void**, unsigned, int> create_stream;
    DriverFunction<void*, int*> get_stream_priority;
    DriverFunction<void*> destroy_stream;
    DriverFunction<void*> synchronize_stream;
    DriverFunction<void*, void*, unsigned> wait_event;

    DriverFunction<void**, unsigned> create_event;
    DriverFunction<void*> destroy_event;
    DriverFunction<void*, void*> record_event;
    DriverFunction<void*> synchronize_event;
    DriverFunction<void*> query_event;
    DriverFunction<float*, void*, void*> get_elapsed_time;

    DriverFunction<void**, const void*> load_module;
    DriverFunction<void*> unload_module;
    DriverFunction<void**, void*, const char*> get_function;
    DriverFunction<uint64_t*, size_t*, void*, const char*> get_global;
    DriverFunction<
        void*,
        unsigned,
        unsigned,
        unsigned,
        unsigned,
        unsigned,
        unsigned,
        unsigned,
        void*,
        void**,
        void**>
        launch_kernel;

    DriverFunction<void*, int> begin_capture;
    DriverFunction<void*, void**> end_capture;
    DriverFunction<void**, void*, unsigned long long> instantiate_graph;
    DriverFunction<void*, void*> launch_graph;
    DriverFunction<void*> destroy_graph_instance;
    DriverFunction<void*> destroy_graph;

    std::optional<DriverLimitApi> limits;
    std::optional<DriverImportApi> imports;
    std::optional<DriverSemaphoreApi> semaphores;
    std::optional<DriverCounterApi> counters;
    std::optional<DriverTextureApi> textures;
    std::optional<DriverDynamicGraphApi> dynamic_graphs;

  private:
    std::string DescribeError(int code) const;
};

}  // namespace chrono_compute
