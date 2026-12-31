// SPDX-License-Identifier: BSD-3-Clause

#include <cstdint>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/array/AnyArray.h"
#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/core/Error.h"
#include "support/DeviceTest.h"

using namespace chrono_compute;

using ARRAY_gradients = DeviceTest;

TEST_F(ARRAY_gradients, carries_a_zeroed_gradient_only_when_asked)
{
    const AnyArray plain = Ones({2}, dtype_for<float>, GetStream());
    const AnyArray tracked = plain.WithGrad(GetStream());

    EXPECT_FALSE(plain.RequiresGrad());
    EXPECT_FALSE(plain.GetGrad().has_value());
    ASSERT_TRUE(tracked.RequiresGrad());
    EXPECT_EQ(tracked.GetPtr(), plain.GetPtr());
    EXPECT_EQ(Array<float>(*tracked.GetGrad()).List(GetStream()), (std::vector<float>{0.0f, 0.0f}));
    EXPECT_FALSE(tracked.Detach().RequiresGrad());
    EXPECT_EQ(tracked.Detach().GetPtr(), plain.GetPtr());
}

TEST_F(ARRAY_gradients, adopts_a_given_gradient_without_copying)
{
    const AnyArray grad = Ones({2}, dtype_for<float>, GetStream());
    const AnyArray tracked = Zeros({2}, dtype_for<float>, GetStream()).WithGrad(grad);

    EXPECT_EQ(tracked.GetGrad()->GetPtr(), grad.GetPtr());
}

TEST_F(ARRAY_gradients, views_keep_the_matching_part_of_the_gradient)
{
    const AnyArray grid = Zeros({2, 3}, dtype_for<float>, GetStream()).WithGrad(GetStream());
    const uint64_t grads = grid.GetGrad()->GetPtr();
    const AnyArray column = grid[{ArraySlice{}, 1}];
    const AnyArray transposed = grid.Transpose();

    EXPECT_EQ(column.GetGrad()->GetPtr(), grads + sizeof(float));
    EXPECT_EQ(column.GetGrad()->GetStrides(), column.GetStrides());
    EXPECT_EQ(transposed.GetGrad()->GetShape(), (std::vector<int32_t>{3, 2}));
    EXPECT_EQ(grid.Reshape({6}).GetGrad()->GetShape(), std::vector<int32_t>{6});
}

TEST_F(ARRAY_gradients, component_views_keep_the_gradient_only_as_the_same_scalar)
{
    const AnyArray points = Zeros({2}, dtype_for<Vec3>, GetStream()).WithGrad(GetStream());
    const AnyArray components = points.View(dtype_for<float>);

    ASSERT_TRUE(components.RequiresGrad());
    EXPECT_EQ(components.GetGrad()->GetShape(), components.GetShape());
    EXPECT_EQ(components.GetGrad()->GetPtr(), points.GetGrad()->GetPtr());
    EXPECT_FALSE(points.View(dtype_for<int32_t>).RequiresGrad());
}

TEST_F(ARRAY_gradients, rejects_gradients_that_do_not_match)
{
    const AnyArray values = Zeros({2}, dtype_for<float>, GetStream());

    EXPECT_THROW(Zeros({2}, dtype_for<int32_t>, GetStream()).WithGrad(GetStream()), ArgumentError);
    EXPECT_THROW(values.WithGrad(Zeros({3}, dtype_for<float>, GetStream())), ArgumentError);
    EXPECT_THROW(values.WithGrad(Zeros({2}, dtype_for<double>, GetStream())), ArgumentError);
}
