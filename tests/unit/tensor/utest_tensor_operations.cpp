// SPDX-License-Identifier: BSD-3-Clause
#include <cmath>
#include <cstddef>
#include <cstdint>
#include <cstring>
#include <limits>
#include <numeric>
#include <random>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/device/device.h"
#include "chrono_compute/device/runtime.h"
#include "chrono_compute/tensor/dtype.h"
#include "chrono_compute/tensor/operations.h"
#include "chrono_compute/util/error.h"
#include "support/backends.h"

namespace chrono_compute::tensor {
namespace {

struct Vertex {
    float position[3];
    uint16_t material;
    uint16_t flags;
};

using Creation = test::BackendTest;

CHRONO_COMPUTE_INSTANTIATE_BACKEND_TESTS(Creation);

TEST_P(Creation, FromHostKeepsTypedValues) {
    const std::vector<int16_t> values = {3, -1, 7};

    const Tensor tensor = FromHost(*GetDevice(), values, "values");

    EXPECT_EQ(tensor.Type(), DType::Int16);
    EXPECT_EQ(tensor.Shape(), (Axes{3}));
    EXPECT_EQ(tensor.Storage().GetBuffer().Label(), "values");
    EXPECT_EQ(Read<int16_t>(tensor), values);
}

TEST_P(Creation, FromHostStoresStructsAsByteRecords) {
    const std::vector<Vertex> vertices(5);

    const Tensor tensor = FromHost(*GetDevice(), vertices);

    EXPECT_EQ(tensor.Type(), DType::UInt8);
    EXPECT_EQ(tensor.Shape(), (Axes{5, int64_t(sizeof(Vertex))}));
    EXPECT_NO_THROW(static_cast<void>(device::Ptr<Vertex>(tensor)));
}

TEST_P(Creation, FromHostNeedsTheShapesBytes) {
    const std::vector<float> values(5);

    EXPECT_THROW(FromHost(*GetDevice(), DType::Float32, values, {2, 3}), util::Error);
}

TEST_P(Creation, ZerosAndFromHostUseTheCurrentDevice) {
    const device::Ref<device::Device> device = GetDevice();
    const device::ScopedDevice scope(device);

    EXPECT_EQ(&Zeros(DType::Bool, {4}).GetDevice(), device.Get());
    EXPECT_EQ(&FromHost(std::vector<double>{1.0}).GetDevice(), device.Get());
    EXPECT_THROW(Zeros(DType::Bool, {-4}), util::Error);
}

TEST_P(Creation, ZerosLikeMatchesTypeShapeAndDevice) {
    const device::Ref<device::Device> device = GetDevice();
    const Tensor strided = Zeros(*device, DType::Int16, {4, 6}).Slice(1, 0, 6, 3);

    const Tensor zeros = ZerosLike(strided);

    EXPECT_EQ(zeros.Type(), DType::Int16);
    EXPECT_EQ(zeros.Shape(), (Axes{4, 2}));
    EXPECT_TRUE(zeros.IsContiguous());
    EXPECT_EQ(&zeros.GetDevice(), device.Get());
    EXPECT_EQ(Read<int16_t>(zeros), std::vector<int16_t>(8, 0));
}

TEST_P(Creation, BorrowsInterleavedCallerMemory) {
    std::vector<Vertex> vertices(4);
    const device::Ref<device::Device> device = GetDevice();
    CHRONO_COMPUTE_SKIP_WITHOUT_FEATURE(*device, device::Feature::HostMemoryAccess);
    CHRONO_COMPUTE_SKIP_WITHOUT_FEATURE(*device, device::Feature::HostMemoryImport);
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

TEST_P(Creation, BorrowsFlippedMemoryFromItsOrigin) {
    std::vector<float> values(4);
    const device::Ref<device::Device> device = GetDevice();
    CHRONO_COMPUTE_SKIP_WITHOUT_FEATURE(*device, device::Feature::HostMemoryAccess);
    CHRONO_COMPUTE_SKIP_WITHOUT_FEATURE(*device, device::Feature::HostMemoryImport);

    const Tensor reversed = Borrow(*device, DType::Float32, values, Layout{{4}, {-1}, 3});

    EXPECT_EQ(reversed.Address(), reinterpret_cast<uintptr_t>(&values[3]));
    EXPECT_EQ(reversed.Storage().HostView().data(), reinterpret_cast<std::byte*>(values.data()));
    EXPECT_EQ(reversed.Storage().Bytes(), 16u);
    EXPECT_THROW(Borrow(*device, DType::Float32, values, Layout{{4}, {-1}}), util::Error);
}

TEST_P(Creation, BorrowRefusesOverlapAndMisalignment) {
    std::vector<float> values(16);
    const device::Ref<device::Device> device = GetDevice();
    CHRONO_COMPUTE_SKIP_WITHOUT_FEATURE(*device, device::Feature::HostMemoryImport);
    const util::Span<std::byte> shifted{reinterpret_cast<std::byte*>(values.data()) + 2, 8};

    EXPECT_THROW(Borrow(*device, DType::Float32, values, Layout{{4, 4}, {1, 1}}), util::Error);
    EXPECT_THROW(Borrow(*device, DType::Float32, values, Layout{{4, 2}, {0, 1}}), util::Error);
    EXPECT_THROW(Borrow(*device, DType::Float32, shifted, {2}), util::Error);
    EXPECT_EQ(Borrow(*device, DType::Float32, values, Layout{{2, 2}, {3, 2}}).Elements(), 4);
    EXPECT_EQ(Borrow(*device, DType::Float32, values, {4, 4}).Strides(), (Axes{4, 1}));
    EXPECT_EQ(Borrow(*device, DType::Float32, values, {0, 4}).Elements(), 0);
}

class Operations : public test::CurrentDeviceTest {
  protected:
    template <class T> Tensor Count(Axes shape) {
        std::vector<T> values(size_t(Zeros(*m_device, TensorElement<T>::kType, shape).Elements()));
        std::iota(values.begin(), values.end(), T(1));
        return FromHost(*m_device, TensorElement<T>::kType, values, shape);
    }

    template <class T> std::vector<T> ReadStorage(const Tensor& tensor) {
        return device::Read<T>(tensor.Storage());
    }
};

CHRONO_COMPUTE_INSTANTIATE_BACKEND_TESTS(Operations);

TEST_P(Operations, ReadsViewsInLogicalOrder) {
    const Tensor grid = Count<int32_t>({3, 4});

    EXPECT_EQ(Read<int32_t>(grid.Slice(1, 1, 3)), (std::vector<int32_t>{2, 3, 6, 7, 10, 11}));
    EXPECT_EQ(Read<int32_t>(grid.Slice(0, 2, -1, -1).Select(1, 0)),
              (std::vector<int32_t>{9, 5, 1}));
    EXPECT_EQ(Read<int32_t>(grid.Permute(std::vector<size_t>{1, 0}).Select(0, 3)),
              (std::vector<int32_t>{4, 8, 12}));
    EXPECT_EQ(Read<int32_t>(grid.Select(0, 1).Reshape({1, 4}).Broadcast({2, 4})),
              (std::vector<int32_t>{5, 6, 7, 8, 5, 6, 7, 8}));
}

TEST_P(Operations, ReadsIntoCallerMemory) {
    const Tensor grid = Count<uint16_t>({2, 3});
    std::vector<uint16_t> columns(4);

    ReadAsync(grid.Slice(1, 0, 3, 2), columns).Wait();

    EXPECT_EQ(columns, (std::vector<uint16_t>{1, 3, 4, 6}));
}

TEST_P(Operations, StridedWritesLeaveGapsAlone) {
    const Tensor grid = Count<float>({2, 4});

    Write(grid.Slice(1, 3, -1, -2), std::vector<float>{-1, -2, -3, -4}).Wait();

    EXPECT_EQ(ReadStorage<float>(grid), (std::vector<float>{1, -2, 3, -1, 5, -4, 7, -3}));
}

TEST_P(Operations, TypedTransfersCheckTheElement) {
    const Tensor floats = Zeros(DType::Float32, {2});

    EXPECT_THROW(Write(floats, std::vector<int32_t>{1, 2}), util::Error);
    EXPECT_THROW(Write(floats, std::vector<float>{1}), util::Error);
    EXPECT_THROW(Read<double>(floats), util::Error);
    EXPECT_NO_THROW(Write(floats, std::vector<std::byte>(8)));
}

TEST_P(Operations, CopiesEveryElementSizeBetweenLayouts) {
    const auto transposes = [this](auto zero) {
        using T = decltype(zero);
        const Tensor source = Count<T>({3, 37});
        const Tensor destination = Zeros(TensorElement<T>::kType, {37, 3});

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

TEST_P(Operations, CopyRefusesMismatchesAndAliasing) {
    const Tensor grid = Count<int32_t>({4, 4});

    EXPECT_THROW(Copy(Zeros(DType::Int32, {4, 3}), grid), util::Error);
    EXPECT_THROW(Copy(Zeros(DType::UInt32, {4, 4}), grid), util::Error);
    EXPECT_THROW(Copy(grid.Slice(0, 0, 2), grid.Slice(0, 1, 3)), util::Error);
    EXPECT_THROW(Copy(grid.Select(0, 0).Reshape({1, 4}).Broadcast({4, 4}), Count<int32_t>({4, 4})),
                 util::Error);

    const device::Ref<device::Device> other = CreateDevice();
    EXPECT_THROW(Copy(grid, Zeros(*other, DType::Int32, {4, 4})), util::Error);
}

TEST_P(Operations, FreeFunctionsRunOnTheTensorsDevice) {
    const device::Ref<device::Device> other = CreateDevice();
    const Tensor elsewhere = Zeros(*other, DType::Int32, {3});

    EXPECT_EQ(&Write(elsewhere, std::vector<int32_t>{4, 5, 6}).Queue(), &other->GetQueue());
    EXPECT_EQ(Read<int32_t>(elsewhere), (std::vector<int32_t>{4, 5, 6}));
}

TEST_P(Operations, FillsPackedAndStridedTensors) {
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

TEST_P(Operations, ContiguousCopiesOnlyWhenItMust) {
    const Tensor grid = Count<int32_t>({2, 3});

    EXPECT_EQ(Contiguous(grid).Address(), grid.Address());
    const Tensor column = Contiguous(grid.Select(1, 2));
    EXPECT_TRUE(column.IsContiguous());
    EXPECT_EQ(Read<int32_t>(column), (std::vector<int32_t>{3, 6}));

    const Tensor clone = Clone(grid);
    EXPECT_NE(clone.Address(), grid.Address());
    EXPECT_EQ(Read<int32_t>(clone), Read<int32_t>(grid));
}

TEST_P(Operations, EmptyTensorsTransferNothing) {
    const Tensor empty = Zeros(DType::Float32, {0, 3}).Slice(1, 0, 3, 2);

    EXPECT_TRUE(Read<float>(empty).empty());
    EXPECT_NO_THROW(Write(empty, std::vector<float>{}).Wait());
    EXPECT_NO_THROW(Copy(empty, Zeros(DType::Float32, {0, 2})).Wait());
    EXPECT_NO_THROW(Fill(empty, 1.0f).Wait());
}

constexpr int kSweepValues = 20000;

template <class T> uint64_t Bits(T value) {
    uint64_t bits = 0;
    std::memcpy(&bits, &value, sizeof(T));
    return bits;
}

uint64_t FromDouble(double value, DType to) {
    return ConvertElement(Bits(value), DType::Float64, to);
}

uint64_t FromInteger(int64_t value, DType to) {
    return ConvertElement(Bits(value), DType::Int64, to);
}

TEST(ConvertElement, FloatsTruncateAndSaturateIntoIntegers) {
    EXPECT_EQ(FromDouble(2.9, DType::Int32), 2u);
    EXPECT_EQ(FromDouble(-2.9, DType::Int32), Bits(int32_t(-2)));
    EXPECT_EQ(FromDouble(-0.5, DType::Int32), 0u);
    EXPECT_EQ(FromDouble(300, DType::Int8), 127u);
    EXPECT_EQ(FromDouble(-300, DType::Int8), 0x80u);
    EXPECT_EQ(FromDouble(-1, DType::UInt8), 0u);
    EXPECT_EQ(FromDouble(std::nan(""), DType::Int32), 0u);
    EXPECT_EQ(FromDouble(INFINITY, DType::UInt16), 0xFFFFu);
    EXPECT_EQ(FromDouble(-INFINITY, DType::Int64), Bits(std::numeric_limits<int64_t>::min()));
    EXPECT_EQ(FromDouble(1e30, DType::Int64), Bits(std::numeric_limits<int64_t>::max()));
    EXPECT_EQ(FromDouble(std::ldexp(1.0, 63), DType::UInt64), uint64_t(1) << 63);
}

TEST(ConvertElement, IntegersWrap) {
    EXPECT_EQ(FromInteger(300, DType::Int8), 44u);
    EXPECT_EQ(ConvertElement(255, DType::UInt8, DType::Int8), 0xFFu);
    EXPECT_EQ(ConvertElement(0xFF, DType::Int8, DType::UInt16), 0xFFFFu);
    EXPECT_EQ(FromInteger(-1, DType::UInt32), 0xFFFFFFFFu);
    EXPECT_EQ(ConvertElement(0xFFFFFFFF, DType::UInt32, DType::Int64), 0xFFFFFFFFu);
}

TEST(ConvertElement, NarrowingFloatsRoundToNearestEven) {
    EXPECT_EQ(FromDouble(1 + std::ldexp(1.0, -24), DType::Float32), Bits(1.0f));
    EXPECT_EQ(FromDouble(1 + 3 * std::ldexp(1.0, -24), DType::Float32),
              Bits(float(1 + std::ldexp(1.0, -22))));
    EXPECT_EQ(FromDouble(65504, DType::Float16), 0x7BFFu);
    EXPECT_EQ(FromDouble(65519, DType::Float16), 0x7BFFu);
    EXPECT_EQ(FromDouble(65520, DType::Float16), 0x7C00u);
    EXPECT_EQ(FromDouble(std::ldexp(1.0, -24), DType::Float16), 0x0001u);
    EXPECT_EQ(FromDouble(std::ldexp(1.0, -25), DType::Float16), 0x0000u);
    EXPECT_EQ(FromDouble(3 * std::ldexp(1.0, -25), DType::Float16), 0x0002u);
    EXPECT_EQ(FromDouble(1.0 / 3.0, DType::Float16), 0x3555u);
    EXPECT_EQ(FromDouble(-0.0, DType::Float16), 0x8000u);
    EXPECT_EQ(FromDouble(1 + std::ldexp(1.0, -8), DType::BFloat16), 0x3F80u);
    EXPECT_EQ(FromDouble(1 + 3 * std::ldexp(1.0, -8), DType::BFloat16), 0x3F82u);
    EXPECT_EQ(FromDouble(std::ldexp(1.0, -1074), DType::Float32), 0u);
}

TEST(ConvertElement, WideningFloatsAreExact) {
    EXPECT_EQ(ConvertElement(0x0001, DType::Float16, DType::Float32),
              Bits(float(std::ldexp(1.0, -24))));
    EXPECT_EQ(ConvertElement(0x7C00, DType::Float16, DType::Float32), 0x7F800000u);
    EXPECT_EQ(ConvertElement(0x7E00, DType::Float16, DType::Float32), 0x7FC00000u);
    EXPECT_EQ(ConvertElement(0x3F81, DType::BFloat16, DType::Float32), 0x3F810000u);
    EXPECT_EQ(ConvertElement(0x00000001, DType::Float32, DType::Float64),
              Bits(std::ldexp(1.0, -149)));
}

TEST(ConvertElement, IntegersRoundIntoFloats) {
    EXPECT_EQ(FromInteger((1 << 24) + 1, DType::Float32), Bits(16777216.0f));
    EXPECT_EQ(FromInteger((1 << 24) + 3, DType::Float32), Bits(16777220.0f));
    EXPECT_EQ(FromInteger(std::numeric_limits<int64_t>::min(), DType::Float32), 0xDF000000u);
    EXPECT_EQ(ConvertElement(~uint64_t(0), DType::UInt64, DType::Float32), 0x5F800000u);
    EXPECT_EQ(ConvertElement(65535, DType::UInt16, DType::Float16), 0x7C00u);
}

TEST(ConvertElement, BoolsMeanNonzero) {
    EXPECT_EQ(FromDouble(std::nan(""), DType::Bool), 1u);
    EXPECT_EQ(FromDouble(-0.0, DType::Bool), 0u);
    EXPECT_EQ(FromDouble(0.25, DType::Bool), 1u);
    EXPECT_EQ(FromInteger(-2, DType::Bool), 1u);
    EXPECT_EQ(ConvertElement(1, DType::Bool, DType::Float32), Bits(1.0f));
    EXPECT_EQ(ConvertElement(1, DType::Bool, DType::Int32), 1u);
}

TEST(ConvertElement, MatchesTheCompilerOnOrdinaryValues) {
    std::mt19937_64 rng(7);
    std::uniform_real_distribution<double> reals(-1e6, 1e6);
    std::uniform_int_distribution<int64_t> integers(std::numeric_limits<int64_t>::min());

    for (int sample = 0; sample < kSweepValues; ++sample) {
        const double real = reals(rng) * std::ldexp(1.0, int(rng() % 40) - 20);
        const int64_t integer = integers(rng) >> (rng() % 64);
        ASSERT_EQ(FromDouble(real, DType::Float32), Bits(float(real))) << real;
        const bool fitsInt32 = std::fabs(real) < std::ldexp(1.0, 31);
        if (fitsInt32) {
            ASSERT_EQ(ConvertElement(Bits(float(real)), DType::Float32, DType::Int32),
                      Bits(int32_t(float(real))))
                << real;
        }
        ASSERT_EQ(FromInteger(integer, DType::Float64), Bits(double(integer))) << integer;
        ASSERT_EQ(FromInteger(integer, DType::Float32), Bits(float(integer))) << integer;
    }
}

std::vector<uint64_t> EdgeValues(DType type) {
    const double reals[] = {0,   -0.0,  1,    -1,       0.5,       -2.75, 1e5,    -1e5,
                            300, 65520, 3e38, INFINITY, -INFINITY, 1e-8,  -1e-30, std::nan("")};
    const int64_t integers[] = {0,
                                1,
                                -1,
                                127,
                                -128,
                                255,
                                300,
                                -300,
                                65535,
                                -70000,
                                1 << 30,
                                -(int64_t(1) << 40),
                                12345,
                                -7,
                                std::numeric_limits<int64_t>::max(),
                                std::numeric_limits<int64_t>::min()};
    std::vector<uint64_t> values;
    values.reserve(std::size(reals));
    for (size_t index = 0; index < std::size(reals); ++index) {
        values.push_back(IsFloat(type) ? FromDouble(reals[index], type)
                                       : FromInteger(integers[index], type));
    }
    return values;
}

std::vector<std::byte> Pack(const std::vector<uint64_t>& values, DType type) {
    std::vector<std::byte> bytes(values.size() * DTypeBytes(type));
    for (size_t index = 0; index < values.size(); ++index) {
        std::memcpy(&bytes[index * DTypeBytes(type)], &values[index], DTypeBytes(type));
    }
    return bytes;
}

TEST_P(Operations, DeviceMatchesTheHostForEveryPair) {
    for (size_t from = 0; from < kDTypeCount; ++from) {
        const DType source = DType(from);
        const std::vector<uint64_t> values = EdgeValues(source);
        const Tensor input = FromHost(source, Pack(values, source), {int64_t(values.size())});

        for (size_t to = 0; to < kDTypeCount; ++to) {
            const DType target = DType(to);
            std::vector<uint64_t> expected;
            expected.reserve(values.size());
            for (const uint64_t value : values) {
                expected.push_back(ConvertElement(value, source, target));
            }
            EXPECT_EQ(Read(AsType(input, target)), Pack(expected, target))
                << DTypeName(source) << " to " << DTypeName(target);
        }
    }
}

TEST_P(Operations, ConvertsStridedViews) {
    const Tensor floats = FromHost(std::vector<float>{0.5f, 1.5f, 2.5f, -3.5f, 4.5f, 300.0f});
    const Tensor grid = floats.Reshape({2, 3});
    const Tensor bytes = Zeros(DType::Int8, {3, 2});

    Convert(bytes.Permute(std::vector<size_t>{1, 0}), grid.Slice(0, 1, -1, -1)).Wait();

    EXPECT_EQ(Read<int8_t>(bytes), (std::vector<int8_t>{-3, 0, 4, 1, 127, 2}));
    EXPECT_EQ(Read<int16_t>(AsType(grid.Select(1, 0), DType::Int16)),
              (std::vector<int16_t>{0, -3}));
}

TEST_P(Operations, ConvertRefusesMismatchedShapesAndAliasing) {
    const Tensor floats = Zeros(DType::Float32, {4});

    EXPECT_THROW(Convert(Zeros(DType::Int32, {3}), floats), util::Error);
    EXPECT_THROW(Convert(floats.Reinterpret(DType::Int32), floats), util::Error);
    EXPECT_THROW(Copy(Zeros(DType::Int32, {4}), floats), util::Error);
}

} // namespace
} // namespace chrono_compute::tensor
