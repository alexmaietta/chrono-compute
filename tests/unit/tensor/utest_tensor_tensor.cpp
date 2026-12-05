// SPDX-License-Identifier: BSD-3-Clause
#include <cstddef>
#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/device/device.h"
#include "chrono_compute/tensor/operations.h"
#include "chrono_compute/tensor/tensor.h"
#include "chrono_compute/util/error.h"
#include "support/backends.h"

namespace chrono_compute::tensor {
namespace {

struct Record {
    float weight;
    uint32_t id;
};

using Tensors = test::BackendTest;

CHRONO_COMPUTE_INSTANTIATE_BACKEND_TESTS(Tensors);

TEST_P(Tensors, DefaultsToPackedStrides) {
    const device::Ref<device::Device> device = GetDevice();
    const Tensor tensor = Zeros(*device, DType::Float32, {2, 3});

    EXPECT_EQ(tensor.Strides(), (Axes{3, 1}));
    EXPECT_EQ(tensor.Elements(), 6);
    EXPECT_EQ(tensor.Bytes(), 24u);
    EXPECT_EQ(tensor.Address(), tensor.Storage().Address());
    EXPECT_TRUE(tensor.IsContiguous());
    EXPECT_EQ(&tensor.GetDevice(), device.Get());
}

TEST_P(Tensors, StorageCoversExactlyTheReachableElements) {
    const device::Ref<device::Device> device = GetDevice();
    const device::Ref<device::Buffer> buffer = device->CreateBuffer({64});

    const Tensor tensor(buffer->Slice(8, 56), DType::UInt16, Layout{{3, 2}, {4, 1}});

    EXPECT_EQ(tensor.Storage().Offset(), 8u);
    EXPECT_EQ(tensor.Storage().Bytes(), 20u);
    EXPECT_FALSE(tensor.IsContiguous());
    EXPECT_THROW(Tensor(buffer->Slice(0, 19), DType::UInt16, Layout{{3, 2}, {4, 1}}), util::Error);
    EXPECT_THROW(Tensor(buffer->All(), DType::UInt16, Layout{{3, 2}, {4}}), util::Error);
    EXPECT_THROW(Tensor(buffer->Slice(1, 8), DType::UInt16, {2}), util::Error);
    EXPECT_THROW(Tensor(buffer->All(), DType::UInt16, {-1}), util::Error);
}

TEST_P(Tensors, SelectAndSliceMoveTheFirstElement) {
    const Tensor tensor = Zeros(*GetDevice(), DType::Float32, {4, 5});

    const Tensor row = tensor.Select(0, 2);
    EXPECT_EQ(row.Shape(), (Axes{5}));
    EXPECT_EQ(row.Address(), tensor.Address() + 40);

    const Tensor columns = tensor.Slice(1, 1, 3);
    EXPECT_EQ(columns.Shape(), (Axes{4, 2}));
    EXPECT_EQ(columns.Strides(), (Axes{5, 1}));
    EXPECT_EQ(columns.Storage().Offset(), 4u);
    EXPECT_FALSE(columns.IsContiguous());

    EXPECT_EQ(tensor.Slice(0, 4, 4).Elements(), 0);
    EXPECT_THROW(tensor.Select(2, 0), util::Error);
    EXPECT_THROW(tensor.Select(0, -1), util::Error);
    EXPECT_THROW(tensor.Slice(1, 3, 6), util::Error);
}

TEST_P(Tensors, StepsSkipAndNegativeStepsFlip) {
    const Tensor image = Zeros(*GetDevice(), DType::Int32, {3, 4});

    const Tensor flipped = image.Slice(0, 2, -1, -1);
    EXPECT_EQ(flipped.Shape(), (Axes{3, 4}));
    EXPECT_EQ(flipped.Strides(), (Axes{-4, 1}));
    EXPECT_EQ(flipped.Address(), image.Address() + 32);
    EXPECT_EQ(flipped.Storage().Offset(), 0u);
    EXPECT_EQ(flipped.Storage().Bytes(), 48u);
    EXPECT_TRUE(flipped.Slice(0, 2, -1, -1).IsContiguous());

    const Tensor even = image.Slice(1, 0, 4, 2);
    EXPECT_EQ(even.Shape(), (Axes{3, 2}));
    EXPECT_EQ(even.Strides(), (Axes{4, 2}));
    const Tensor oddBackwards = image.Slice(1, 3, -1, -2);
    EXPECT_EQ(oddBackwards.Shape(), (Axes{3, 2}));
    EXPECT_EQ(oddBackwards.Address(), image.Address() + 12);

    EXPECT_EQ(image.Slice(0, -1, -1, -1).Elements(), 0);
    EXPECT_THROW(image.Slice(1, 0, 4, 0), util::Error);
    EXPECT_THROW(image.Slice(1, 4, 0, -1), util::Error);
}

TEST_P(Tensors, ReshapeViewsStridedTensorsWhenItCan) {
    const Tensor batch = Zeros(*GetDevice(), DType::Float32, {2, 6, 3, 4, 4});
    const Tensor colors = batch.Slice(4, 0, 3);

    const Tensor byWorld = colors.Reshape({2, 3, 2, 3, 4, 3});
    EXPECT_EQ(byWorld.Strides(), (Axes{288, 96, 48, 16, 4, 1}));
    EXPECT_EQ(byWorld.Address(), colors.Address());
    EXPECT_EQ(colors.Reshape({2, 6, 3, 4, 3, 1}).Shape().size(), 6u);
    EXPECT_EQ(batch.Reshape({12, 48}).Strides(), (Axes{48, 1}));

    EXPECT_THROW(colors.Reshape({2, 6, 36}), util::Error);
    EXPECT_THROW(batch.Reshape({5}), util::Error);
}

TEST_P(Tensors, PermutesAxesAndStrides) {
    const Tensor tensor = Zeros(*GetDevice(), DType::Float64, {2, 3, 4});
    const size_t order[] = {2, 0, 1};

    const Tensor permuted = tensor.Permute(order);

    EXPECT_EQ(permuted.Shape(), (Axes{4, 2, 3}));
    EXPECT_EQ(permuted.Strides(), (Axes{1, 12, 4}));
    const size_t repeated[] = {0, 0, 1};
    EXPECT_THROW(tensor.Permute(repeated), util::Error);
}

TEST_P(Tensors, BroadcastRepeatsWithZeroStrides) {
    const Tensor pose = Zeros(*GetDevice(), DType::Float32, {1, 7});

    const Tensor everyWorld = pose.Broadcast({5, 3, 7});

    EXPECT_EQ(everyWorld.Strides(), (Axes{0, 0, 1}));
    EXPECT_EQ(everyWorld.Storage().Bytes(), 28u);
    EXPECT_THROW(pose.Broadcast({5, 2, 6}), util::Error);
    EXPECT_THROW(pose.Broadcast({7}), util::Error);
}

TEST_P(Tensors, ReinterpretRescalesThePackedLastAxis) {
    const device::Ref<device::Device> device = GetDevice();
    const Tensor colors = Zeros(*device, DType::UInt8, {2, 3, 4});

    const Tensor words = colors.Reinterpret(DType::UInt32);
    EXPECT_EQ(words.Shape(), (Axes{2, 3, 1}));
    EXPECT_EQ(words.Strides(), (Axes{3, 1, 1}));
    EXPECT_EQ(words.Address(), colors.Address());
    EXPECT_EQ(words.Reinterpret(DType::UInt8).Shape(), colors.Shape());
    EXPECT_EQ(colors.Slice(0, 1, -1, -1).Reinterpret(DType::Int32).Strides(), (Axes{-3, 1, 1}));
    EXPECT_EQ(colors.Slice(2, 0, 4, 2).Reinterpret(DType::Int8).Strides(), (Axes{12, 4, 2}));

    EXPECT_THROW(colors.Slice(2, 0, 3).Reinterpret(DType::UInt32), util::Error);
    EXPECT_THROW(colors.Slice(2, 0, 4, 2).Reinterpret(DType::UInt16), util::Error);
    EXPECT_THROW(Zeros(*device, DType::Float32, {3}).Slice(0, 1, 3).Reinterpret(DType::Float64),
                 util::Error);
}

TEST_P(Tensors, PointersCheckTheirElements) {
    const device::Ref<device::Device> device = GetDevice();
    const Tensor floats = Zeros(*device, DType::Float32, {8});

    const device::Ptr<float> pointer = floats;
    EXPECT_EQ(pointer.address, floats.Address());
    EXPECT_THROW(static_cast<void>(device::Ptr<int32_t>(floats)), util::Error);
    EXPECT_THROW(static_cast<void>(device::Ptr<float>(floats.Slice(0, 0, 8, 2))), util::Error);

    EXPECT_NO_THROW(
        static_cast<void>(device::Ptr<Record>(Zeros(*device, DType::UInt8, {3, sizeof(Record)}))));
    EXPECT_NO_THROW(static_cast<void>(device::Ptr<Record>(Zeros(*device, DType::Int32, {3, 2}))));
    EXPECT_THROW(static_cast<void>(device::Ptr<Record>(floats)), util::Error);
}

TEST_P(Tensors, LanesNeedAPackedLastAxis) {
    const Tensor tensor = Zeros(*GetDevice(), DType::Float32, {4, 3});

    EXPECT_NO_THROW(tensor.RequireElement(DType::Float32, 3));
    EXPECT_THROW(tensor.RequireElement(DType::Float32, 4), util::Error);
    EXPECT_THROW(
        tensor.Slice(1, 0, 3).Permute(std::vector<size_t>{1, 0}).RequireElement(DType::Float32, 4),
        util::Error);
    EXPECT_THROW(tensor.RequireElement<double>(), util::Error);
}

} // namespace
} // namespace chrono_compute::tensor
