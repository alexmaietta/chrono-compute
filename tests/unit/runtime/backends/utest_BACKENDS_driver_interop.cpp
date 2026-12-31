// SPDX-License-Identifier: BSD-3-Clause

#include <fcntl.h>

#include <memory>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/backends/cuda_hip/DriverInterop.h"

using namespace chrono_compute;

namespace {

DriverImportApi CreateImportApi(HandleOwner owner)
{
    DriverImportApi api = {};
    api.import_memory.call = [](void**, const DriverMemoryImport*) { return 0; };
    api.map_memory.call = [](uint64_t*, void*, const DriverMemoryMapping*) { return 0; };
    api.destroy_import.call = [](void*) { return 0; };
    api.handle_owner = owner;
    return api;
}

std::shared_ptr<const DriverContext> CreateContext(HandleOwner owner)
{
    DriverApi api = {};
    api.retain_context.call = [](void**, int) { return 0; };
    api.release_context.call = [](int) { return 0; };
    api.get_context.call = [](void**) { return 0; };
    api.set_context.call = [](void*) { return 0; };
    api.synchronize.call = [] { return 0; };
    api.get_pool.call = [](void**, int) { return 1; };
    api.free.call = [](uint64_t) { return 0; };
    api.create_stream.call = [](void**, unsigned, int) { return 0; };
    api.destroy_stream.call = [](void*) { return 0; };
    api.imports = CreateImportApi(owner);

    auto vendor = std::make_shared<const DriverVendor>(DriverVendor{nullptr, api, nullptr});
    return std::make_shared<const DriverContext>(std::move(vendor), DriverTarget{});
}

bool IsOpen(int descriptor)
{
    return fcntl(descriptor, F_GETFD) != -1;
}

int ImportDescriptor(HandleOwner owner)
{
    constexpr size_t block_size = 16;
    const int descriptor = open("/dev/null", O_RDONLY);
    SharedBlock block(SharedHandle(descriptor), block_size, false);
    const DriverMappedBlock mapped(CreateContext(owner), block);
    return descriptor;
}

}  // namespace

TEST(BACKENDS_driver_interop, closes_descriptors_the_driver_does_not_take)
{
    EXPECT_FALSE(IsOpen(ImportDescriptor(HandleOwner::Caller)));
}

TEST(BACKENDS_driver_interop, leaves_descriptors_the_driver_takes_open)
{
    const int descriptor = ImportDescriptor(HandleOwner::Driver);

    EXPECT_TRUE(IsOpen(descriptor));
    const SharedHandle closed_by_the_test(descriptor);
}
