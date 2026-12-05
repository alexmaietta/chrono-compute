// SPDX-License-Identifier: BSD-3-Clause
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <numeric>
#include <type_traits>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/device/device.h"
#include "chrono_compute/device/runtime.h"
#include "chrono_compute/tensor/dlpack.h"
#include "chrono_compute/tensor/operations.h"
#include "chrono_compute/util/error.h"
#include "support/backends.h"

namespace chrono_compute::tensor {
namespace {

constexpr DLDataType kFloat32{kDLFloat, 32, 1};
constexpr DLDataType kInt32{kDLInt, 32, 1};

struct ForeignDesc {
    void* data;
    DLDataType type = kFloat32;
    std::vector<int64_t> shape;
    std::vector<int64_t> strides;
    uint64_t byteOffset = 0;
    uint64_t flags = 0;
    DLDevice device{kDLCPU, 0};
};

template <class Managed> struct Produced {
    Managed managed;
    std::vector<int64_t> shape;
    std::vector<int64_t> strides;
    int* released;
};

template <class Managed> Managed* Produce(const ForeignDesc& desc, int& released) {
    auto* produced = new Produced<Managed>{{}, desc.shape, desc.strides, &released};
    Managed& managed = produced->managed;
    managed.manager_ctx = produced;
    managed.deleter = [](Managed* self) {
        auto* owner = static_cast<Produced<Managed>*>(self->manager_ctx);
        ++*owner->released;
        delete owner;
    };
    if constexpr (std::is_same_v<Managed, DLManagedTensorVersioned>) {
        managed.version = {DLPACK_MAJOR_VERSION, DLPACK_MINOR_VERSION};
        managed.flags = desc.flags;
    }
    managed.dl_tensor = {desc.data,
                         desc.device,
                         int32_t(desc.shape.size()),
                         desc.type,
                         produced->shape.data(),
                         desc.strides.empty() ? nullptr : produced->strides.data(),
                         desc.byteOffset};
    return &managed;
}

uint64_t AddressOf(const void* pointer) {
    return reinterpret_cast<uintptr_t>(pointer);
}

class DLPack : public ::testing::Test {
  protected:
    DLManagedTensorVersioned* Produce(const ForeignDesc& desc) {
        return tensor::Produce<DLManagedTensorVersioned>(desc, m_released);
    }

    Tensor Count(Axes shape) {
        std::vector<int32_t> values(size_t(Zeros(DType::Int32, shape).Elements()));
        std::iota(values.begin(), values.end(), 0);
        return FromHost(values).Reshape(shape);
    }

    std::vector<float> m_values{1.0f, 2.0f, 3.0f, 4.0f, 5.0f, 6.0f};
    int m_released = 0;
    device::Ref<device::Device> m_device = device::Device::Create({device::Backend::Cpu});
    device::ScopedDevice m_scope{m_device};
};

TEST_F(DLPack, ExportsTheLayoutAndOffsetOfViews) {
    const Tensor view = Count({3, 4}).Slice(0, 2, -1, -1).Slice(1, 1, 4, 2);

    DLManagedTensorVersioned* managed = ToDLPack(view);
    const DLTensor& exported = managed->dl_tensor;
    int32_t first = 0;
    std::memcpy(&first, static_cast<std::byte*>(exported.data) + exported.byte_offset,
                sizeof(first));

    EXPECT_EQ(managed->version.major, DLPACK_MAJOR_VERSION);
    EXPECT_EQ(managed->flags, 0u);
    EXPECT_EQ(exported.device.device_type, kDLCPU);
    EXPECT_EQ(exported.dtype.code, kDLInt);
    EXPECT_EQ(exported.dtype.bits, 32);
    EXPECT_EQ(std::vector<int64_t>(exported.shape, exported.shape + exported.ndim),
              (std::vector<int64_t>{3, 2}));
    EXPECT_EQ(std::vector<int64_t>(exported.strides, exported.strides + exported.ndim),
              (std::vector<int64_t>{-4, 2}));
    EXPECT_EQ(AddressOf(exported.data) + exported.byte_offset, view.Address());
    EXPECT_EQ(first, 9);
    managed->deleter(managed);
}

TEST_F(DLPack, ExportWaitsForTheTensorsQueue) {
    const Tensor values = Zeros(DType::Float32, {4});
    Fill(values, 2.0f);

    DLManagedTensorVersioned* managed = ToDLPack(values);
    float first = 0.0f;
    std::memcpy(&first, managed->dl_tensor.data, sizeof(first));

    EXPECT_EQ(first, 2.0f);
    managed->deleter(managed);
}

TEST_F(DLPack, CpuExportsTakeNoStreamOrOtherDevice) {
    const Tensor values = Zeros(DType::Float32, {4});

    EXPECT_THROW(ToDLPack(values, {5, std::nullopt}), util::UnsupportedError);
    EXPECT_THROW(ToDLPack(values, {std::nullopt, DLDevice{kDLCUDA, 0}}), util::UnsupportedError);
    DLManagedTensorVersioned* unordered = ToDLPack(values, {kUnorderedStream, DLDevice{kDLCPU, 0}});
    unordered->deleter(unordered);
}

TEST_F(DLPack, ImportBorrowsHostMemoryUntilTheTensorIsGone) {
    {
        const Tensor imported = FromDLPack(Produce({m_values.data(), kFloat32, {2, 3}, {3, 1}}));
        Fill(imported.Select(0, 1), 0.5f).Wait();

        EXPECT_EQ(imported.Address(), AddressOf(m_values.data()));
        EXPECT_EQ(imported.Shape(), (Axes{2, 3}));
        EXPECT_EQ(m_released, 0);
    }

    EXPECT_EQ(m_values, (std::vector<float>{1.0f, 2.0f, 3.0f, 0.5f, 0.5f, 0.5f}));
    EXPECT_EQ(m_released, 1);
}

TEST_F(DLPack, ImportsFlippedViewsLanesAndMissingStrides) {
    const Tensor flipped =
        FromDLPack(Produce({m_values.data(), kFloat32, {3}, {-2}, 4 * sizeof(float)}));
    const Tensor pairs = FromDLPack(Produce({m_values.data(), {kDLFloat, 32, 2}, {3}, {}}));

    EXPECT_EQ(Read<float>(flipped), (std::vector<float>{5.0f, 3.0f, 1.0f}));
    EXPECT_EQ(pairs.Shape(), (Axes{3, 2}));
    EXPECT_EQ(pairs.Strides(), (Axes{2, 1}));
    EXPECT_EQ(Read<float>(pairs.Select(1, 1)), (std::vector<float>{2.0f, 4.0f, 6.0f}));
}

TEST_F(DLPack, ImportRefusesWhatItCannotBorrowAndReleasesIt) {
    DLManagedTensorVersioned* futureVersion = Produce({m_values.data(), kFloat32, {6}, {1}});
    futureVersion->version.major = DLPACK_MAJOR_VERSION + 1;
    std::vector<std::byte> bytes(16);

    EXPECT_THROW(FromDLPack(Produce(
                     {m_values.data(), kFloat32, {6}, {1}, 0, DLPACK_FLAG_BITMASK_READ_ONLY})),
                 util::Error);
    EXPECT_THROW(FromDLPack(Produce({m_values.data(), kFloat32, {4, 2}, {0, 1}})), util::Error);
    EXPECT_THROW(FromDLPack(Produce({bytes.data(), kFloat32, {2}, {1}, 1})), util::Error);
    EXPECT_THROW(FromDLPack(Produce({m_values.data(), kFloat32, {6}, {1}, 0, 0, {kDLCUDA, 1}})),
                 util::UnsupportedError);
    EXPECT_THROW(FromDLPack(Produce({m_values.data(), {kDLComplex, 64, 1}, {3}, {1}})),
                 util::UnsupportedError);
    EXPECT_THROW(FromDLPack(futureVersion), util::UnsupportedError);
    EXPECT_EQ(m_released, 6);
}

TEST_F(DLPack, ImportNeedsADeviceThatBorrowsHostMemory) {
    device::DeviceDesc desc;
    desc.backend = device::Backend::Cpu;
    desc.withheld = {device::Feature::HostMemoryImport};
    const device::Ref<device::Device> sealed = device::Device::Create(desc);

    EXPECT_THROW(FromDLPack(*sealed, Produce({m_values.data(), kFloat32, {6}, {1}})),
                 util::UnsupportedError);
    EXPECT_EQ(m_released, 1);
}

TEST_F(DLPack, ReadAccessBorrowsReadOnlyAndOverlappingTensors) {
    const ImportDesc reading{Access::Read, CopyPolicy::Never};

    const Tensor broadcast = FromDLPack(
        Produce({m_values.data(), kFloat32, {4, 2}, {0, 1}, 0, DLPACK_FLAG_BITMASK_READ_ONLY}),
        reading);

    EXPECT_EQ(broadcast.Address(), AddressOf(m_values.data()));
    EXPECT_EQ(Read<float>(broadcast.Select(0, 3)), (std::vector<float>{1.0f, 2.0f}));
}

TEST_F(DLPack, CopyPoliciesCopyOnlyWhenAllowed) {
    const ImportDesc ifNeeded{Access::Write, CopyPolicy::IfNeeded};
    const ImportDesc always{Access::Write, CopyPolicy::Always};
    std::vector<std::byte> bytes(sizeof(float) + 1);
    const float value = 7.5f;
    std::memcpy(bytes.data() + 1, &value, sizeof(value));

    const Tensor readOnly = FromDLPack(
        Produce({m_values.data(), kFloat32, {3}, {2}, 0, DLPACK_FLAG_BITMASK_READ_ONLY}), ifNeeded);
    const Tensor misaligned = FromDLPack(Produce({bytes.data(), kFloat32, {1}, {1}, 1}), ifNeeded);
    const Tensor copied = FromDLPack(Produce({m_values.data(), kInt32, {2}, {1}}), always);
    m_values[0] = -1.0f;

    EXPECT_NE(readOnly.Address(), AddressOf(m_values.data()));
    EXPECT_EQ(Read<float>(readOnly), (std::vector<float>{1.0f, 3.0f, 5.0f}));
    EXPECT_EQ(Read<float>(misaligned), (std::vector<float>{7.5f}));
    EXPECT_NE(copied.Address(), AddressOf(m_values.data()));
    EXPECT_EQ(copied.Type(), DType::Int32);
}

TEST_F(DLPack, UnversionedTensorsImportToo) {
    DLManagedTensor* managed =
        tensor::Produce<DLManagedTensor>({m_values.data(), kFloat32, {6}, {1}}, m_released);

    const Tensor imported = FromDLPack(managed);

    EXPECT_EQ(imported.Address(), AddressOf(m_values.data()));
    EXPECT_EQ(Read<float>(imported.Slice(0, 4, 6)), (std::vector<float>{5.0f, 6.0f}));
}

TEST_F(DLPack, RoundTripsReturnTheSameMemory) {
    const Tensor grid = Count({3, 4});

    const Tensor imported = FromDLPack(ToDLPack(grid.Slice(1, 1, 3)));

    EXPECT_EQ(imported.Address(), grid.Address() + sizeof(int32_t));
    EXPECT_EQ(imported.Strides(), (Axes{4, 1}));
    EXPECT_EQ(Read<int32_t>(imported), (std::vector<int32_t>{1, 2, 5, 6, 9, 10}));
}

using DLPackDevices = test::CurrentDeviceTest;

TEST_P(DLPackDevices, ExportOnlyHostAddresses) {
    if (m_device->Adapter().addressSpace == device::AddressSpace::Host) {
        GTEST_SKIP() << "host addresses export as kDLCPU";
    }
    const Tensor values = Zeros(DType::Float32, {4});

    EXPECT_THROW(DLPackDevice(values), util::UnsupportedError);
    EXPECT_THROW(ToDLPack(values), util::UnsupportedError);
}

CHRONO_COMPUTE_INSTANTIATE_BACKEND_TESTS(DLPackDevices);

} // namespace
} // namespace chrono_compute::tensor
