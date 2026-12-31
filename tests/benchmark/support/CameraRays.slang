// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/types/Vector.h"

static const Vec3 camera_eye = Vec3(0.0, 0.0, 3.0);
static const float camera_reach = 1.0e6;

Vec3 FindCameraDirection(int pixel, int width)
{
    static const float tan_half_fov = 0.4663077;
    Vec2 cell = Vec2(float(pixel % width), float(pixel / width)) + 0.5;
    Vec2 screen = cell / float(width) * 2.0 - 1.0;
    return normalize(Vec3(screen * tan_half_fov, -1.0));
}
