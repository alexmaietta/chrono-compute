// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/runtime/types/Prelude.h"

enum class DrawKind : int32_t {
    Bits,
    Unit,
    FloatRange,
    UintRange,
    IntRange,
    Bernoulli,
    Normal,
    Exponential,
    Poisson,
};

struct WarpMeasures {
    float disk_radius;
    float unit_ring_radius;
    float ring_radius;
    float sphere_surface_radius;
    float sphere_radius;
    float hemisphere_surface_pdf;
    float cosine_hemisphere_pdf;
    float hemisphere_height;
    float square_pdf;
    float cube_pdf;
    float smallest_triangle_weight;
    float edge_disk_pdf;
    float inner_ring_pdf;
    float outer_ring_pdf;
    float edge_sphere_pdf;
    float edge_hemisphere_pdf;
};
