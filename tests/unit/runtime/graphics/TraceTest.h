// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include <cstdint>
#include <vector>

#include "chrono_compute/runtime/array/Array.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/device/TypedKernel.h"
#include "chrono_compute/runtime/graphics/BottomLevelAccelerationStructure.h"
#include "chrono_compute/runtime/graphics/InstanceAccelerationStructure.h"
#include "chrono_compute/runtime/types/Transform.h"
#include "support/DeviceTest.h"
#include "utest_GRAPHICS_graphics_kernels.h"

namespace chrono_compute {

struct TraceHit {
    float t;
    int32_t instance;
    int32_t custom_index;
    int32_t primitive;
};

class TraceTest : public DeviceTest {
  protected:
    void SetUp() override
    {
        if (!GetDevice().SupportsRayTracing())
            GTEST_SKIP() << "Needs ray tracing";
    }

    static constexpr Transform identity = {{0.0f, 0.0f, 0.0f}, {0.0f, 0.0f, 0.0f, 1.0f}};
    static constexpr uint8_t visible = 0xFF;
    static constexpr float miss = -1.0f;
    static constexpr graphics::AccelerationStructureOptions updatable = {
        graphics::BuildPreference::FastTrace,
        true
    };

    static std::vector<Vec3> ListTriangleCorners(float height)
    {
        return {{0.0f, 0.0f, height}, {1.0f, 0.0f, height}, {0.0f, 1.0f, height}};
    }

    static Array<Vec3> MakeTriangle(float height)
    {
        return Array<Vec3>(ListTriangleCorners(height), GetStream());
    }

    static Array<int32_t> MakeIndices()
    {
        return Array<int32_t>({0, 1, 2}, GetStream());
    }

    static std::vector<graphics::TriangleGeometry> MakeTriangleGeometries(float height)
    {
        return {graphics::TriangleGeometry{MakeTriangle(height), MakeIndices()}};
    }

    static graphics::BottomLevelAccelerationStructure BuildTriangle(
        float height,
        const graphics::BottomLevelOptions& options = {}
    )
    {
        return graphics::BottomLevelAccelerationStructure(
            MakeTriangleGeometries(height), options, GetStream()
        );
    }

    template <typename T>
    static Array<T, 2> MakeRows(const std::vector<std::vector<T>>& rows)
    {
        std::vector<T> values;
        for (const std::vector<T>& row : rows)
            values.insert(values.end(), row.begin(), row.end());

        const int32_t row_count = static_cast<int32_t>(rows.size());
        const int32_t column_count = rows.empty() ? 0 : static_cast<int32_t>(rows.front().size());
        return Array<T, 2>(Array<T>(values, GetStream()).GetBuffer(), {row_count, column_count});
    }

    static graphics::InstanceAccelerationStructure PlaceOne(
        const graphics::BottomLevelAccelerationStructure& bottom_level,
        const Transform& pose
    )
    {
        const graphics::InstanceAccelerationStructure instances(
            {bottom_level}, {1, 1}, {}, GetStream()
        );
        instances.Rebuild(
            {MakeRows<Transform>({{pose}}),
             MakeRows<int32_t>({{0}}),
             MakeRows<uint8_t>({{visible}})},
            GetStream()
        );
        return instances;
    }

    static TraceHit TraceDown(uint64_t structure, const Vec3& origin, uint32_t ray_flags = 0)
    {
        const Array<Vec4> hits = Zeros<Vec4>({1}, GetStream());
        Launch(
            graphics_test::TraceDown, {1, 1, 1}, {structure, origin, ray_flags, hits}, GetStream()
        );

        const Vec4 hit = hits.List(GetStream()).front();
        return {
            hit.x,
            static_cast<int32_t>(hit.y),
            static_cast<int32_t>(hit.z),
            static_cast<int32_t>(hit.w)
        };
    }
};

}  // namespace chrono_compute
