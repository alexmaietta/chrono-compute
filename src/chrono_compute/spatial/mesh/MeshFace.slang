// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/spatial/bvh/BvhData.h"
#include "chrono_compute/spatial/mesh/MeshData.h"

namespace chrono_compute {

struct MeshFace : IDifferentiable {
    Vec3 a;
    Vec3 b;
    Vec3 c;

    [Differentiable] Vec3 Interpolate(float u, float v)
    {
        return a * u + b * v + c * (1.0 - u - v);
    }

    [Differentiable] Vec2 FindWeights(Vec3 point)
    {
        Vec3 area_normal = FindAreaNormal();
        float area_square = dot(area_normal, area_normal);
        return Vec2(dot(area_normal, cross(c - b, point - b)) / area_square,
                    dot(area_normal, cross(a - c, point - c)) / area_square);
    }

    Vec3 FindLower()
    {
        return min(min(a, b), c);
    }

    Vec3 FindUpper()
    {
        return max(max(a, b), c);
    }

    [Differentiable] Vec3 FindAreaNormal()
    {
        return cross(b - a, c - a);
    }

    bool IsSliver()
    {
        static const float thinnest_shape = 1.0e-6;
        Vec3 ab = b - a;
        Vec3 ac = c - a;
        Vec3 bc = c - b;

        float edge_squares = dot(ab, ab) + dot(ac, ac) + dot(bc, bc);
        return length(cross(ab, ac)) / edge_squares < thinnest_shape;
    }

    [Differentiable] Vec2 FindClosestWeights(Vec3 point)
    {
        Vec3 ab = b - a;
        Vec3 ac = c - a;

        Vec3 ap = point - a;
        float d1 = dot(ab, ap);
        float d2 = dot(ac, ap);
        if (d1 <= 0.0 && d2 <= 0.0)
            return Vec2(1.0, 0.0);

        Vec3 bp = point - b;
        float d3 = dot(ab, bp);
        float d4 = dot(ac, bp);
        if (d3 >= 0.0 && d4 <= d3)
            return Vec2(0.0, 1.0);

        float vc = d1 * d4 - d3 * d2;
        if (vc <= 0.0 && d1 >= 0.0 && d3 <= 0.0)
        {
            float along_ab = d1 / (d1 - d3);
            return Vec2(1.0 - along_ab, along_ab);
        }

        Vec3 cp = point - c;
        float d5 = dot(ab, cp);
        float d6 = dot(ac, cp);
        if (d6 >= 0.0 && d5 <= d6)
            return Vec2(0.0, 0.0);

        float vb = d5 * d2 - d1 * d6;
        if (vb <= 0.0 && d2 >= 0.0 && d6 <= 0.0)
            return Vec2(1.0 - d2 / (d2 - d6), 0.0);

        float va = d3 * d6 - d5 * d4;
        if (va <= 0.0 && d4 - d3 >= 0.0 && d5 - d6 >= 0.0)
        {
            float along_bc = (d4 - d3) / ((d4 - d3) + (d5 - d6));
            return Vec2(0.0, 1.0 - along_bc);
        }

        float inverse_total = 1.0 / (va + vb + vc);
        float weight_b = vb * inverse_total;
        float weight_c = vc * inverse_total;
        return Vec2(1.0 - weight_b - weight_c, weight_b);
    }

    Vec2 FindFurthestWeights(Vec3 point)
    {
        Vec3 pa = point - a;
        Vec3 pb = point - b;
        Vec3 pc = point - c;
        float a_square = dot(pa, pa);
        float b_square = dot(pb, pb);
        float c_square = dot(pc, pc);

        if (a_square > b_square && a_square > c_square)
            return Vec2(1.0, 0.0);
        if (b_square > c_square)
            return Vec2(0.0, 1.0);
        return Vec2(0.0, 0.0);
    }

    Vec3 FindClosestPoint(Vec3 point)
    {
        Vec3 area_normal = FindAreaNormal();
        bool is_flat = dot(area_normal, area_normal) == 0.0;
        if (is_flat)
            return FindClosestPointOnLongestEdge(point);

        Vec2 weights = FindClosestWeights(point);
        return Interpolate(weights.x, weights.y);
    }

    Vec3 FindClosestPointOnLongestEdge(Vec3 point)
    {
        Vec3 ab = b - a;
        Vec3 ac = c - a;
        Vec3 bc = c - b;
        float ab_square = dot(ab, ab);
        float ac_square = dot(ac, ac);
        float bc_square = dot(bc, bc);

        bool is_ab_longest = ab_square >= ac_square && ab_square >= bc_square;
        bool is_ac_longest = !is_ab_longest && ac_square >= bc_square;
        Vec3 start = is_ab_longest || is_ac_longest ? a : b;
        Vec3 edge = is_ab_longest ? ab : (is_ac_longest ? ac : bc);

        float edge_square = dot(edge, edge);
        if (edge_square == 0.0)
            return start;
        return start + clamp(dot(point - start, edge) / edge_square, 0.0, 1.0) * edge;
    }

    float FindSolidAngle(Vec3 point)
    {
        Vec3 qa = a - point;
        Vec3 qb = b - point;
        Vec3 qc = c - point;
        float a_length = length(qa);
        float b_length = length(qb);
        float c_length = length(qc);
        if (a_length == 0.0 || b_length == 0.0 || c_length == 0.0)
            return 0.0;

        qa /= a_length;
        qb /= b_length;
        qc /= c_length;
        float numerator = dot(qa, cross(qb - qa, qc - qa));
        if (numerator == 0.0)
            return 0.0;

        float denominator = 1.0 + dot(qa, qb) + dot(qa, qc) + dot(qb, qc);
        return 2.0 * atan2(numerator, denominator);
    }
}

extension MeshIndices {
    bool AreShort()
    {
        return value_mask != ~0u;
    }

    uint64_t Locate(int i)
    {
        return address + uint64_t(int64_t(i) * stride);
    }

    int LoadShort(uint64_t location)
    {
        uint word = *Ptr<uint>(location & ~uint64_t(3));
        uint shift = 8 * (uint(location) & 2);
        return int((word >> shift) & value_mask);
    }

    int3 LoadTriangle(int face)
    {
#ifdef CHRONO_COMPUTE_DEBUG
        return int3(this[3 * face], this[3 * face + 1], this[3 * face + 2]);
#else
        uint64_t a = Locate(3 * face);
        uint64_t b = a + uint64_t(int64_t(stride));
        uint64_t c = b + uint64_t(int64_t(stride));
        if (AreShort())
            return int3(LoadShort(a), LoadShort(b), LoadShort(c));
        return int3(*Ptr<int>(a), *Ptr<int>(b), *Ptr<int>(c));
#endif
    }

    __subscript(int i)->int
    {
        get
        {
#ifdef CHRONO_COMPUTE_DEBUG
            if (i < 0 || i >= count)
            {
                RaiseIndexFault(0, i, count);
                return 0;
            }
#endif
            uint64_t location = Locate(i);
            return AreShort() ? LoadShort(location) : *Ptr<int>(location);
        }
    }
}

interface FaceSource {
    [Differentiable] MeshFace LoadFace(int face);
}

extension MeshData : FaceSource {
    int CountFaces()
    {
        return indices.count / 3;
    }

    [Differentiable] MeshFace LoadFace(int face)
    {
        return LoadCorners(points, face);
    }

    [Differentiable] MeshFace LoadCorners(GradArrayView<Vec3> values, int face)
    {
        int3 corners = indices.LoadTriangle(face);
        return {values[corners.x], values[corners.y], values[corners.z]};
    }

    float FindAverageEdgeLength()
    {
        int face_count = CountFaces();
        if (face_count == 0)
            return 0.0;

        return *total_edge_length / float(3 * face_count);
    }

    bool HasMoments()
    {
        return uint64_t(moments) != 0;
    }

    BvhData LoadBvh()
    {
        return *Ptr<BvhData>(bvh);
    }
}

MeshData MeshGet(uint64_t id)
{
    return *Ptr<MeshData>(id);
}

}  // namespace chrono_compute
