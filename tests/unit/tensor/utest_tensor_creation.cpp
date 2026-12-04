// SPDX-License-Identifier: BSD-3-Clause
#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/device/device.h"
#include "chrono_compute/device/runtime.h"
#include "chrono_compute/tensor/creation.h"
#include "chrono_compute/util/error.h"

namespace chrono_compute::tensor {
namespace {

struct Vertex {
    float position[3];
    uint16_t material;
    uint16_t flags;
};

device::Ref<device::Device> CreateDevice() {
    return device::Device::Create({device::Backend::Cpu});
}

template <class T> std::vector<T> ReadStorage(const Tensor& tensor) {
    return tensor.GetDevice().GetQueue().ReadAsync(tensor.Storage()).Values<T>();
}

TEST(Creation, FromHostKeepsTypedValues) {
    const std::vector<int16_t> values = {3, -1, 7};

    const Tensor tensor = FromHost(*CreateDevice(), values, "values");

    EXPECT_EQ(tensor.Type(), DType::Int16);
    EXPECT_EQ(tensor.Shape(), (Axes{3}));
    EXPECT_EQ(tensor.Storage().GetBuffer().Label(), "values");
    EXPECT_EQ(ReadStorage<int16_t>(tensor), values);
}

TEST(Creation, FromHostStoresStructsAsByteRecords) {
    const std::vector<Vertex> vertices(5);

    const Tensor tensor = FromHost(*CreateDevice(), vertices);

    EXPECT_EQ(tensor.Type(), DType::UInt8);
    EXPECT_EQ(tensor.Shape(), (Axes{5, int64_t(sizeof(Vertex))}));
    EXPECT_NO_THROW(static_cast<void>(device::Ptr<Vertex>(tensor)));
}

TEST(Creation, FromHostNeedsTheShapesBytes) {
    const std::vector<float> values(5);

    EXPECT_THROW(FromHost(*CreateDevice(), DType::Float32, values, {2, 3}), util::Error);
}

TEST(Creation, ZerosAndFromHostUseTheCurrentDevice) {
    const device::Ref<device::Device> device = CreateDevice();
    const device::ScopedDevice scope(device);

    EXPECT_EQ(&Zeros(DType::Bool, {4}).GetDevice(), device.Get());
    EXPECT_EQ(&FromHost(std::vector<double>{1.0}).GetDevice(), device.Get());
    EXPECT_THROW(Zeros(DType::Bool, {-4}), util::Error);
}

TEST(Creation, ZerosLikeMatchesTypeShapeAndDevice) {
    const device::Ref<device::Device> device = CreateDevice();
    const Tensor strided = Zeros(*device, DType::Int16, {4, 6}).Slice(1, 0, 6, 3);

    const Tensor zeros = ZerosLike(strided);

    EXPECT_EQ(zeros.Type(), DType::Int16);
    EXPECT_EQ(zeros.Shape(), (Axes{4, 2}));
    EXPECT_TRUE(zeros.IsContiguous());
    EXPECT_EQ(&zeros.GetDevice(), device.Get());
    EXPECT_EQ(ReadStorage<int16_t>(zeros), std::vector<int16_t>(8, 0));
}

TEST(Creation, BorrowsInterleavedCallerMemory) {
    std::vector<Vertex> vertices(4);
    const device::Ref<device::Device> device = CreateDevice();
    const int64_t vertexFloats = sizeof(Vertex) / sizeof(float);
    const int64_t vertexShorts = sizeof(Vertex) / sizeof(uint16_t);

    const Tensor positions =
        Borrow(*device, DType::Float32, vertices, Layout{{4, 3}, {vertexFloats, 1}});
    const Tensor materials = Borrow(*device, DType::UInt16, vertices,
                                    Layout{{4}, {vertexShorts}, offsetof(Vertex, material) / 2});

    EXPECT_EQ(positions.Storage().HostView().data(), reinterpret_cast<std::byte*>(vertices.data()));
    EXPECT_EQ(positions.Storage().Bytes(), 3 * sizeof(Vertex) + 12);
    EXPECT_EQ(materials.Address(), reinterpret_cast<uintptr_t>(&vertices[0].material));
    EXPECT_THROW(Borrow(*device, DType::Float32, vertices, Layout{{5, 3}, {vertexFloats, 1}}),
                 util::Error);
}

TEST(Creation, BorrowsFlippedMemoryFromItsOrigin) {
    std::vector<float> values(4);
    const device::Ref<device::Device> device = CreateDevice();

    const Tensor reversed = Borrow(*device, DType::Float32, values, Layout{{4}, {-1}, 3});

    EXPECT_EQ(reversed.Address(), reinterpret_cast<uintptr_t>(&values[3]));
    EXPECT_EQ(reversed.Storage().HostView().data(), reinterpret_cast<std::byte*>(values.data()));
    EXPECT_EQ(reversed.Storage().Bytes(), 16u);
    EXPECT_THROW(Borrow(*device, DType::Float32, values, Layout{{4}, {-1}}), util::Error);
}

TEST(Creation, BorrowRefusesOverlapAndMisalignment) {
    std::vector<float> values(16);
    const device::Ref<device::Device> device = CreateDevice();
    const util::Span<std::byte> shifted{reinterpret_cast<std::byte*>(values.data()) + 2, 8};

    EXPECT_THROW(Borrow(*device, DType::Float32, values, Layout{{4, 4}, {1, 1}}), util::Error);
    EXPECT_THROW(Borrow(*device, DType::Float32, values, Layout{{4, 2}, {0, 1}}), util::Error);
    EXPECT_THROW(Borrow(*device, DType::Float32, shifted, {2}), util::Error);
    EXPECT_EQ(Borrow(*device, DType::Float32, values, Layout{{2, 2}, {3, 2}}).Elements(), 4);
    EXPECT_EQ(Borrow(*device, DType::Float32, values, {4, 4}).Strides(), (Axes{4, 1}));
    EXPECT_EQ(Borrow(*device, DType::Float32, values, {0, 4}).Elements(), 0);
}

} // namespace
} // namespace chrono_compute::tensor
