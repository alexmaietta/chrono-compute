// SPDX-License-Identifier: BSD-3-Clause
#include <cstdint>
#include <numeric>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/device/device.h"
#include "chrono_compute/device/runtime.h"
#include "chrono_compute/tensor/operations.h"
#include "chrono_compute/util/error.h"
#include "chrono_compute_tensor_tests/views.h"
#include "support/backends.h"

namespace chrono_compute::tensor {
namespace {

constexpr uint kScaledElements = 6;

struct Pair {
    int32_t first;
    int32_t second;
};

using FloatGrid = TensorView<float, 2>;
using IntegerRow = TensorView<int32_t, 1>;
using PairRow = TensorView<Pair, 1>;

class Views : public test::CurrentDeviceTest {
  protected:
    template <class T> Tensor Upload(const std::vector<T>& values, Axes shape) {
        const Tensor uploaded = FromHost(values).Reshape(shape);
        device::Synchronize();
        return uploaded;
    }

    Tensor Count(Axes shape) {
        std::vector<int32_t> values(size_t(Zeros(DType::Int32, shape).Elements()));
        std::iota(values.begin(), values.end(), 0);
        return Upload(values, shape);
    }
};

CHRONO_COMPUTE_INSTANTIATE_BACKEND_TESTS(Views);

TEST_P(Views, IndexLogicalElementsOfStridedTensors) {
    CHRONO_COMPUTE_SKIP_WITHOUT_FEATURE(*m_device, device::Feature::HostMemoryAccess);

    const Tensor grid = Count({3, 4});
    const TensorView<int32_t, 2> view = grid.Slice(0, 2, -1, -1).Slice(1, 1, 4, 2);
    const uint index[2] = {1, 1};

    EXPECT_EQ(view.shape[0], 3u);
    EXPECT_EQ(view.shape[1], 2u);
    EXPECT_EQ(view.strides[0], -4);
    EXPECT_EQ(view.Load(0, 0), 9);
    EXPECT_EQ(view.Load(2, 1), 3);
    EXPECT_EQ(view.Load(index), 7);
    EXPECT_TRUE(view.Contains(2, 1));
    EXPECT_FALSE(view.Contains(3, 0));
    EXPECT_FALSE(view.Contains(0, 2));

    view.Store(1, 0, -1);
    EXPECT_EQ(Read<int32_t>(grid)[5], -1);
}

TEST_P(Views, RecordsFoldTheLastAxis) {
    CHRONO_COMPUTE_SKIP_WITHOUT_FEATURE(*m_device, device::Feature::HostMemoryAccess);

    const Tensor pairs = Count({3, 2, 2});

    const TensorView<Pair, 2> all = pairs;
    const TensorView<Pair, 1> seconds = pairs.Select(1, 1);

    EXPECT_EQ(all.strides[0], 2);
    EXPECT_EQ(all.Load(2, 1).first, 10);
    EXPECT_EQ(all.Load(2, 1).second, 11);
    EXPECT_EQ(seconds.strides[0], 2);
    EXPECT_EQ(seconds.Load(1).first, 6);
}

TEST_P(Views, ConversionsRefuseWhatAViewCannotAddress) {
    const Tensor grid = Count({4, 3});
    const Tensor bytes = Upload(std::vector<uint8_t>(16), {16});
    const Tensor scalar = grid.Select(0, 0).Select(0, 0);

    EXPECT_THROW(static_cast<void>(static_cast<FloatGrid>(grid)), util::Error);
    EXPECT_THROW(static_cast<void>(static_cast<IntegerRow>(grid)), util::Error);
    EXPECT_THROW(static_cast<void>(static_cast<PairRow>(grid.Slice(1, 0, 2))), util::Error);
    EXPECT_THROW(static_cast<void>(static_cast<PairRow>(grid.Slice(1, 0, 2).Slice(1, 1, -1, -1))),
                 util::Error);
    EXPECT_THROW(static_cast<void>(static_cast<PairRow>(bytes.Slice(0, 1, 9).Reshape({1, 8}))),
                 util::Error);
    EXPECT_THROW(static_cast<void>(static_cast<IntegerRow>(scalar.Broadcast({int64_t(1) << 32}))),
                 util::Error);
    EXPECT_THROW(static_cast<void>(static_cast<ScalarView<1>>(grid)), util::Error);
}

TEST_P(Views, ScalarViewsConvertAnyDtypeThroughFloat) {
    CHRONO_COMPUTE_SKIP_WITHOUT_FEATURE(*m_device, device::Feature::HostMemoryAccess);

    const Tensor bytes = Upload(std::vector<uint8_t>{0, 7, 200, 255}, {2, 2});
    const Tensor halves = Zeros(DType::Float16, {2, 2});
    const ScalarView<2> source = bytes.Permute(std::vector<size_t>{1, 0});
    const ScalarView<2> destination = halves;
    const ScalarView<2> saturating = bytes;

    destination.Store(0, 0, source.Load(1, 1) + 0.25f);
    destination.Store(1, 1, 0.5f);
    saturating.Store(0, 0, 300.7f);
    saturating.Store(0, 1, -3.0f);

    EXPECT_EQ(source.Load(0, 1), 200.0f);
    EXPECT_EQ(Read<uint16_t>(halves.Reinterpret(DType::UInt16)),
              (std::vector<uint16_t>{0x5BFA, 0, 0, 0x3800}));
    EXPECT_EQ(Read<uint8_t>(bytes), (std::vector<uint8_t>{255, 0, 200, 255}));
}

TEST_P(Views, KernelsAndTheHostRunTheSameViewCode) {
    CHRONO_COMPUTE_SKIP_WITHOUT_FEATURE(*m_device, device::Feature::HostMemoryAccess);

    const Tensor source =
        Upload(std::vector<float>{0.5f, 1.0f, 30.0f, 4.0f, 100.0f, 200.0f}, {2, 3})
            .Slice(0, 1, -1, -1);
    const Tensor onDevice = Zeros(DType::UInt8, {3, 2}).Permute(std::vector<size_t>{1, 0});
    const Tensor onHost = Zeros(DType::UInt8, {3, 2}).Permute(std::vector<size_t>{1, 0});
    ::test::kernels::ScaleViewParams params{source, onDevice, 2.5f, 0};

    device::Launch(::test::kernels::ScaleView, device::Threads(kScaledElements), params).Wait();
    params.destination = onHost;
    for (uint thread = 0; thread < kScaledElements; ++thread) {
        ::test::kernels::ScaleElement(params, thread);
    }

    EXPECT_EQ(Read<uint8_t>(onHost), (std::vector<uint8_t>{10, 250, 255, 1, 2, 75}));
    EXPECT_EQ(Read<uint8_t>(onDevice), Read<uint8_t>(onHost));
}

} // namespace
} // namespace chrono_compute::tensor
