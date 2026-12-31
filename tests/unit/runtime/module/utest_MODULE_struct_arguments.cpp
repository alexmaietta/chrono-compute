// SPDX-License-Identifier: BSD-3-Clause

#include <optional>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/array/tape/Tape.h"
#include "support/DeviceTest.h"
#include "utest_MODULE_struct_arguments_kernels.h"

using namespace chrono_compute;
using module_test::Layer;
using module_test::LayerStack;

namespace {

class MODULE_struct_arguments : public DeviceTest {
  protected:
    static StructArguments<LayerStack> StackLayers(
        const Array<float>& base,
        const Array<float>& cover,
        const Array<float>& varnish,
        const Array<float>& sums
    )
    {
        const Stream stream = GetStream();
        const Array<Layer> covers = CreateLayers({cover, 10.0f, 2.0f});
        const Array<Layer> varnishes = CreateLayers({varnish, 1000.0f, 0.0f});
        const Array<float> first({0.5f, 0.25f}, stream);
        const Array<float> second({100.0f, 200.0f}, stream);
        return {{base, 3.0f, 1.0f}, {first, second}, covers, varnishes, sums};
    }

    static Array<Layer> CreateLayers(const StructArguments<Layer>& layer)
    {
        return Array<Layer>(std::vector<StructArguments<Layer>>{layer}, GetStream());
    }

    static std::vector<Array<float>> ReuseFreedMemory()
    {
        constexpr int32_t reused_block_count = 64;
        GetStream().Synchronize();
        std::vector<Array<float>> reused;
        for (int32_t block = 0; block < reused_block_count; ++block)
            reused.push_back(Zeros<float, 1>({2}, GetStream()));
        return reused;
    }
};

}  // namespace

TEST_F(MODULE_struct_arguments, keep_their_arrays_until_the_launch)
{
    const Stream stream = GetStream();
    const Array<float> sums = Zeros<float, 1>({2}, stream);
    const StructArguments<LayerStack> stack = StackLayers(
        Array<float>({1.0f, 2.0f}, stream),
        Array<float>({4.0f, 5.0f}, stream),
        Array<float>({6.0f, 7.0f}, stream),
        sums
    );
    const std::vector<Array<float>> reused = ReuseFreedMemory();

    Launch(module_test::SumLayers, {2, 1, 1}, {stack}, stream);

    EXPECT_EQ(sums.List(stream), (std::vector<float>{6146.5f, 7259.25f}));
}

TEST_F(MODULE_struct_arguments, carry_the_gradients_of_nested_arrays)
{
    const Stream stream = GetStream();
    const Array<float> base = Array<float>({1.0f, 2.0f}, stream).WithGrad(stream);
    const Array<float> cover = Array<float>({4.0f, 5.0f}, stream).WithGrad(stream);
    const Array<float> varnish = Array<float>({6.0f, 7.0f}, stream).WithGrad(stream);
    const Array<float> sums = Zeros<float, 1>({2}, stream).WithGrad(stream);
    Tape tape;
    {
        const ScopedTape recording(tape);
        Launch(
            module_test::SumLayers, {2, 1, 1}, {StackLayers(base, cover, varnish, sums)}, stream
        );
    }
    const std::vector<Array<float>> reused = ReuseFreedMemory();

    tape.Backward({{sums, Ones<float, 1>({2}, stream)}});
    EXPECT_EQ(base.GetGrad()->List(stream), (std::vector<float>{3.0f, 3.0f}));
    EXPECT_EQ(cover.GetGrad()->List(stream), (std::vector<float>{10.0f, 10.0f}));
    EXPECT_EQ(varnish.GetGrad()->List(stream), (std::vector<float>{1000.0f, 1000.0f}));

    tape.Zero();
    EXPECT_EQ(base.GetGrad()->List(stream), (std::vector<float>{0.0f, 0.0f}));
    EXPECT_EQ(cover.GetGrad()->List(stream), (std::vector<float>{0.0f, 0.0f}));
}

TEST_F(MODULE_struct_arguments, stay_with_slices_and_clones_of_their_array)
{
    const Stream stream = GetStream();
    const Array<float> plain({1.0f, 2.0f}, stream);
    const Array<float> sums = Zeros<float, 1>({2}, stream);
    const auto copy_layers = [&] {
        const std::vector<StructArguments<Layer>> layers = {
            {plain, 0.0f, 0.0f},
            {Array<float>({4.0f, 5.0f}, stream), 10.0f, 2.0f},
        };
        const Array<Layer> all(layers, stream);
        return Clone(all[ArraySlice{1, 2}], stream);
    };
    const Array<Layer> covers = copy_layers();
    const std::vector<Array<float>> reused = ReuseFreedMemory();

    Launch(
        module_test::SumLayers,
        {2, 1, 1},
        {{{plain, 0.0f, 0.0f}, {plain, plain}, covers, covers, sums}},
        stream
    );

    EXPECT_EQ(sums.List(stream), (std::vector<float>{86.0f, 108.0f}));
}
