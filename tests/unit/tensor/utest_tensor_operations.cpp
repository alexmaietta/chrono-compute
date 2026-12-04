// SPDX-License-Identifier: BSD-3-Clause
#include <cstddef>
#include <cstdint>
#include <numeric>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/device/device.h"
#include "chrono_compute/device/runtime.h"
#include "chrono_compute/tensor/dtype.h"
#include "chrono_compute/tensor/operations.h"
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

TEST(Creation, FromHostKeepsTypedValues) {
    const std::vector<int16_t> values = {3, -1, 7};

    const Tensor tensor = FromHost(*CreateDevice(), values, "values");

    EXPECT_EQ(tensor.Type(), DType::Int16);
    EXPECT_EQ(tensor.Shape(), (Axes{3}));
    EXPECT_EQ(tensor.Storage().GetBuffer().Label(), "values");
    EXPECT_EQ(Read<int16_t>(tensor), values);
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
    EXPECT_EQ(Read<int16_t>(zeros), std::vector<int16_t>(8, 0));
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

class Operations : public ::testing::Test {
  protected:
    template <class T> Tensor Count(Axes shape) {
        std::vector<T> values(size_t(Zeros(*m_device, TensorElement<T>::type, shape).Elements()));
        std::iota(values.begin(), values.end(), T(1));
        return FromHost(*m_device, TensorElement<T>::type, values, shape);
    }

    template <class T> std::vector<T> ReadStorage(const Tensor& tensor) {
        return device::Read<T>(tensor.Storage());
    }

    device::Ref<device::Device> m_device = device::Device::Create({device::Backend::Cpu});
    device::ScopedDevice m_scope{m_device};
};

TEST_F(Operations, ReadsViewsInLogicalOrder) {
    const Tensor grid = Count<int32_t>({3, 4});

    EXPECT_EQ(Read<int32_t>(grid.Slice(1, 1, 3)), (std::vector<int32_t>{2, 3, 6, 7, 10, 11}));
    EXPECT_EQ(Read<int32_t>(grid.Slice(0, 2, -1, -1).Select(1, 0)),
              (std::vector<int32_t>{9, 5, 1}));
    EXPECT_EQ(Read<int32_t>(grid.Permute(std::vector<size_t>{1, 0}).Select(0, 3)),
              (std::vector<int32_t>{4, 8, 12}));
    EXPECT_EQ(Read<int32_t>(grid.Select(0, 1).Reshape({1, 4}).Broadcast({2, 4})),
              (std::vector<int32_t>{5, 6, 7, 8, 5, 6, 7, 8}));
}

TEST_F(Operations, ReadsIntoCallerMemory) {
    const Tensor grid = Count<uint16_t>({2, 3});
    std::vector<uint16_t> columns(4);

    ReadAsync(grid.Slice(1, 0, 3, 2), columns).Wait();

    EXPECT_EQ(columns, (std::vector<uint16_t>{1, 3, 4, 6}));
}

TEST_F(Operations, StridedWritesLeaveGapsAlone) {
    const Tensor grid = Count<float>({2, 4});

    Write(grid.Slice(1, 3, -1, -2), std::vector<float>{-1, -2, -3, -4}).Wait();

    EXPECT_EQ(ReadStorage<float>(grid), (std::vector<float>{1, -2, 3, -1, 5, -4, 7, -3}));
}

TEST_F(Operations, TypedTransfersCheckTheElement) {
    const Tensor floats = Zeros(DType::Float32, {2});

    EXPECT_THROW(Write(floats, std::vector<int32_t>{1, 2}), util::Error);
    EXPECT_THROW(Write(floats, std::vector<float>{1}), util::Error);
    EXPECT_THROW(Read<double>(floats), util::Error);
    EXPECT_NO_THROW(Write(floats, std::vector<std::byte>(8)));
}

TEST_F(Operations, CopiesEveryElementSizeBetweenLayouts) {
    const auto transposes = [this](auto zero) {
        using T = decltype(zero);
        const Tensor source = Count<T>({3, 37});
        const Tensor destination = Zeros(TensorElement<T>::type, {37, 3});

        Copy(destination.Permute(std::vector<size_t>{1, 0}), source).Wait();

        const std::vector<T> moved = Read<T>(destination);
        EXPECT_EQ(moved[1], T(38));
        EXPECT_EQ(moved[3 * 36 + 2], T(111));
    };
    transposes(int8_t());
    transposes(int16_t());
    transposes(float());
    transposes(double());
}

TEST_F(Operations, CopyRefusesMismatchesAndAliasing) {
    const Tensor grid = Count<int32_t>({4, 4});

    EXPECT_THROW(Copy(Zeros(DType::Int32, {4, 3}), grid), util::Error);
    EXPECT_THROW(Copy(Zeros(DType::UInt32, {4, 4}), grid), util::Error);
    EXPECT_THROW(Copy(grid.Slice(0, 0, 2), grid.Slice(0, 1, 3)), util::Error);
    EXPECT_THROW(Copy(grid.Select(0, 0).Reshape({1, 4}).Broadcast({4, 4}), Count<int32_t>({4, 4})),
                 util::Error);

    const device::Ref<device::Device> other = device::Device::Create({device::Backend::Cpu});
    EXPECT_THROW(Copy(grid, Zeros(*other, DType::Int32, {4, 4})), util::Error);
}

TEST_F(Operations, FreeFunctionsRunOnTheTensorsDevice) {
    const device::Ref<device::Device> other = device::Device::Create({device::Backend::Cpu});
    const Tensor elsewhere = Zeros(*other, DType::Int32, {3});

    EXPECT_EQ(Write(elsewhere, std::vector<int32_t>{4, 5, 6}).queue, &other->GetQueue());
    EXPECT_EQ(Read<int32_t>(elsewhere), (std::vector<int32_t>{4, 5, 6}));
}

TEST_F(Operations, FillsPackedAndStridedTensors) {
    const Tensor bytes = Zeros(DType::UInt8, {3});
    const Tensor doubles = Zeros(DType::Float64, {2});
    const Tensor grid = Zeros(DType::Float32, {2, 3});

    Fill(bytes, uint8_t(7));
    Fill(doubles, 0.5);
    Fill(grid.Slice(1, 1, 3), 2.0f);
    Fill(grid.Select(0, 1), 1.0f);

    EXPECT_EQ(Read<uint8_t>(bytes), (std::vector<uint8_t>{7, 7, 7}));
    EXPECT_EQ(Read<double>(doubles), (std::vector<double>{0.5, 0.5}));
    EXPECT_EQ(Read<float>(grid), (std::vector<float>{0, 2, 2, 1, 1, 1}));
    EXPECT_THROW(Fill(grid, 1), util::Error);
}

TEST_F(Operations, ContiguousCopiesOnlyWhenItMust) {
    const Tensor grid = Count<int32_t>({2, 3});

    EXPECT_EQ(Contiguous(grid).Address(), grid.Address());
    const Tensor column = Contiguous(grid.Select(1, 2));
    EXPECT_TRUE(column.IsContiguous());
    EXPECT_EQ(Read<int32_t>(column), (std::vector<int32_t>{3, 6}));

    const Tensor clone = Clone(grid);
    EXPECT_NE(clone.Address(), grid.Address());
    EXPECT_EQ(Read<int32_t>(clone), Read<int32_t>(grid));
}

TEST_F(Operations, EmptyTensorsTransferNothing) {
    const Tensor empty = Zeros(DType::Float32, {0, 3}).Slice(1, 0, 3, 2);

    EXPECT_TRUE(Read<float>(empty).empty());
    EXPECT_NO_THROW(Write(empty, std::vector<float>{}).Wait());
    EXPECT_NO_THROW(Copy(empty, Zeros(DType::Float32, {0, 2})).Wait());
    EXPECT_NO_THROW(Fill(empty, 1.0f).Wait());
}

} // namespace
} // namespace chrono_compute::tensor
