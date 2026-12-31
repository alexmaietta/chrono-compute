// SPDX-License-Identifier: BSD-3-Clause

#include <functional>
#include <vector>

#include <gtest/gtest.h>

#include "chrono_compute/autodiff/Jacobian.h"
#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/module/Map.h"
#include "support/DeviceTest.h"

using namespace chrono_compute;

namespace {

class AUTODIFF_jacobian : public DeviceTest {
  protected:
    AUTODIFF_jacobian()
        : m_points(
              Array<Vec3>({{1.0f, 2.0f, 3.0f}, {4.0f, 5.0f, 6.0f}}, GetStream())
                  .WithGrad(GetStream())
          ),
          m_scales(Array<float>({2.0f, 3.0f}, GetStream()).WithGrad(GetStream()))
    {
    }

    static std::vector<AnyArray> Weigh(const std::vector<AnyArray>& inputs)
    {
        const MapFunction weigh = {
            "Weigh", "[Differentiable] float Weigh(Vec3 p, float s) { return s * p.x * p.y; }"
        };
        return {Map(weigh, {inputs[0], inputs[1]}, GetStream())};
    }

    AnyArray m_points;
    AnyArray m_scales;
};

void ExpectNear(const std::vector<Vec3>& found, const std::vector<Vec3>& expected, float tolerance)
{
    ASSERT_EQ(found.size(), expected.size());
    for (size_t index = 0; index < found.size(); ++index)
    {
        SCOPED_TRACE(index);
        EXPECT_NEAR(found[index].x, expected[index].x, tolerance);
        EXPECT_NEAR(found[index].y, expected[index].y, tolerance);
        EXPECT_NEAR(found[index].z, expected[index].z, tolerance);
    }
}

}  // namespace

TEST_F(AUTODIFF_jacobian, matches_the_analytic_derivatives)
{
    const std::vector<Vec3> by_points = {
        {4.0f, 2.0f, 0.0f}, {0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f}, {15.0f, 12.0f, 0.0f}
    };

    const std::vector<autodiff::JacobianBlock> exact =
        autodiff::Jacobian(Weigh, {m_points, m_scales}, GetStream());
    const std::vector<autodiff::JacobianBlock> estimated =
        autodiff::JacobianFd(Weigh, {m_points, m_scales}, GetStream());

    ASSERT_EQ(exact.size(), 2u);
    ASSERT_EQ(estimated.size(), 2u);
    ExpectNear(Array<Vec3, 2>(exact[0].derivatives).List(GetStream()), by_points, 1e-5f);
    ExpectNear(Array<Vec3, 2>(estimated[0].derivatives).List(GetStream()), by_points, 2e-2f);
    EXPECT_EQ(
        (Array<float, 2>(exact[1].derivatives).List(GetStream())),
        (std::vector<float>{2.0f, 0.0f, 0.0f, 20.0f})
    );
}

TEST_F(AUTODIFF_jacobian, skips_inputs_without_a_gradient)
{
    const std::vector<autodiff::JacobianBlock> blocks =
        autodiff::Jacobian(Weigh, {m_points.Detach(), m_scales}, GetStream());

    ASSERT_EQ(blocks.size(), 1u);
    EXPECT_EQ(blocks[0].input, 1u);
    EXPECT_EQ(blocks[0].output, 0u);
}
