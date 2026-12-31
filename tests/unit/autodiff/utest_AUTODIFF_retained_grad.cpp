// SPDX-License-Identifier: BSD-3-Clause

#include <optional>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/array/tape/Tape.h"
#include "chrono_compute/runtime/core/Error.h"
#include "chrono_compute/runtime/module/Map.h"
#include "support/DeviceTest.h"

using namespace chrono_compute;

namespace {

class AUTODIFF_retained_grad : public DeviceTest {
  protected:
    static AnyArray Track(const std::vector<float>& values)
    {
        return Array<float>(values, GetStream()).WithGrad(GetStream());
    }

    static std::vector<float> ListGrad(const AnyArray& array)
    {
        return Array<float>(*array.GetGrad()).List(GetStream());
    }

    static void Square(const AnyArray& values, const AnyArray& squares)
    {
        const MapFunction square = {
            "Square", "[Differentiable] float Square(float v) { return v * v; }"
        };
        Map(square, {values}, squares, GetStream());
    }
};

}  // namespace

TEST_F(AUTODIFF_retained_grad, keeps_the_gradient_of_a_written_array)
{
    for (const bool check_overwrites : {false, true})
    {
        SCOPED_TRACE(check_overwrites);
        const AnyArray values = Track({2.0f, 3.0f});
        const AnyArray consumed = Track({0.0f, 0.0f});
        const AnyArray retained = Track({0.0f, 0.0f}).WithRetainedGrad();
        const AnyArray results = Track({0.0f, 0.0f});

        Tape tape({check_overwrites});
        {
            const ScopedTape recording(tape);
            Square(values, consumed);
            Square(consumed, retained);
            Square(retained, results);
        }
        tape.Backward({{results, OnesLike(results, GetStream())}});

        EXPECT_EQ(ListGrad(consumed), (std::vector<float>{0.0f, 0.0f}));
        EXPECT_EQ(ListGrad(retained), (std::vector<float>{32.0f, 162.0f}));
        EXPECT_EQ(ListGrad(values), (std::vector<float>{1024.0f, 17496.0f}));
    }
}

TEST_F(AUTODIFF_retained_grad, survives_views_and_copies)
{
    const AnyArray values = Track({2.0f, 3.0f, 4.0f});
    const AnyArray copied = Track({0.0f, 0.0f, 0.0f}).WithRetainedGrad();
    const AnyArray tail = copied[{ArraySlice{1, 3}}];
    const AnyArray results = Track({0.0f, 0.0f});
    ASSERT_TRUE(tail.RetainsGrad());

    Tape tape;
    {
        const ScopedTape recording(tape);
        Copy(copied, values, GetStream());
        Square(tail, results);
    }
    tape.Backward({{results, OnesLike(results, GetStream())}});

    EXPECT_EQ(ListGrad(copied), (std::vector<float>{0.0f, 6.0f, 8.0f}));
    EXPECT_EQ(ListGrad(values), (std::vector<float>{0.0f, 6.0f, 8.0f}));

    tape.Zero();
    EXPECT_EQ(ListGrad(copied), (std::vector<float>{0.0f, 0.0f, 0.0f}));
}

TEST_F(AUTODIFF_retained_grad, needs_a_gradient)
{
    const AnyArray plain = Array<float>({1.0f}, GetStream());

    EXPECT_THROW(plain.WithRetainedGrad(), ArgumentError);
    EXPECT_FALSE(Track({1.0f}).WithRetainedGrad().Detach().RetainsGrad());
}
