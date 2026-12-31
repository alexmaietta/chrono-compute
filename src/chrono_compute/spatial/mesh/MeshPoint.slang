// SPDX-License-Identifier: BSD-3-Clause

#pragma once

#include "chrono_compute/math/random/Random.slang"
#include "chrono_compute/spatial/mesh/MeshRay.slang"

namespace chrono_compute {

struct MeshQueryPoint : IDifferentiable {
    bool result;
    float sign;
    int face;
    float u;
    float v;

    __init()
    {
        result = false;
        sign = 0.0;
        face = 0;
        u = 0.0;
        v = 0.0;
    }

    [Differentiable] __init(uint64_t id, Vec3 point, no_diff float max_dist)
    {
        MeshQueryPoint found = no_diff FindFaceSignedByRays(MeshGet(id), point, max_dist);
        this = TrackClosestPoint(found, MeshGet(id), point);
    }
}

[Differentiable]
MeshQueryPoint ProjectOntoFace<Faces : FaceSource>(no_diff MeshQueryPoint found, no_diff Faces faces, Vec3 point)
{
    Vec2 weights = faces.LoadFace(found.face).FindClosestWeights(point);
    MeshQueryPoint projected = found;
    projected.u = weights.x;
    projected.v = weights.y;
    return projected;
}

[BackwardDerivative(TrackClosestPointBackward)]
MeshQueryPoint TrackClosestPoint<Faces : FaceSource>(no_diff MeshQueryPoint found, no_diff Faces faces, Vec3 point)
{
    return found;
}

void TrackClosestPointBackward<Faces : FaceSource>(MeshQueryPoint found,
                                                   Faces faces,
                                                   inout DifferentialPair<Vec3> point,
                                                   MeshQueryPoint.Differential slope)
{
    if (found.result)
        bwd_diff(ProjectOntoFace<Faces>)(found, faces, point, slope);
    else
        point = diffPair(point.p, Vec3.dzero());
}

MeshQueryPoint DescribeFacePoint(int face, Vec2 weights)
{
    MeshQueryPoint found = MeshQueryPoint();
    found.result = face >= 0;
    if (!found.result)
        return found;

    found.face = face;
    found.u = weights.x;
    found.v = weights.y;
    return found;
}

float SquareDistanceToBox(Vec3 point, Vec3 lower, Vec3 upper)
{
    Vec3 offset = clamp(point, lower, upper) - point;
    return dot(offset, offset);
}

float SquareFurthestDistanceToBox(Vec3 point, Vec3 lower, Vec3 upper)
{
    Vec3 offset = max(abs(point - lower), abs(point - upper));
    return dot(offset, offset);
}

interface FaceSearch {
    float RankNode(Vec3 lower, Vec3 upper);
    bool Reaches(float rank);
    [mutating] void Consider(int face, MeshFace corners);
}

void SearchFaces<Search : FaceSearch>(MeshData mesh, inout Search search)
{
    BvhData bvh = mesh.LoadBvh();
    if (bvh.item_count == 0)
        return;

    int stack[bvh_stack_size];
    stack[0] = bvh.root;
    int stack_count = 1;
    while (stack_count > 0)
    {
        BvhNode node = bvh.LoadNode(stack[--stack_count]);
        if (!search.Reaches(search.RankNode(node.lower, node.upper)))
            continue;

        if (node.IsLeaf())
        {
            for (int position = node.GetFirstItem(); position < node.GetEndItem(); ++position)
            {
                int face = bvh.primitives[position];
                search.Consider(face, mesh.LoadFace(face));
            }
            continue;
        }

        BvhNode left = bvh.LoadNode(node.GetLeft());
        BvhNode right = bvh.LoadNode(node.GetRight());
        float left_rank = search.RankNode(left.lower, left.upper);
        float right_rank = search.RankNode(right.lower, right.upper);

        bool is_left_nearer = left_rank < right_rank;
        int nearer = is_left_nearer ? node.GetLeft() : node.GetRight();
        int farther = is_left_nearer ? node.GetRight() : node.GetLeft();
        float nearer_rank = is_left_nearer ? left_rank : right_rank;
        float farther_rank = is_left_nearer ? right_rank : left_rank;
        if (search.Reaches(farther_rank))
            stack[stack_count++] = farther;
        if (search.Reaches(nearer_rank))
            stack[stack_count++] = nearer;
    }
}

struct ClosestFaceSearch : FaceSearch {
    Vec3 point;
    float best_square;
    int face;
    Vec2 weights;

    __init(Vec3 point, float max_dist)
    {
        this.point = point;
        this.best_square = max_dist * max_dist;
        this.face = -1;
        this.weights = Vec2(0.0);
    }

    float RankNode(Vec3 lower, Vec3 upper)
    {
        return SquareDistanceToBox(point, lower, upper);
    }

    bool Reaches(float rank)
    {
        return rank < best_square;
    }

    [mutating] void Consider(int face, MeshFace corners)
    {
        if (corners.IsSliver())
            return;

        Vec2 weights = corners.FindClosestWeights(point);
        Vec3 offset = corners.Interpolate(weights.x, weights.y) - point;
        float square = dot(offset, offset);
        if (square >= best_square)
            return;

        this.best_square = square;
        this.face = face;
        this.weights = weights;
    }
}

struct FurthestFaceSearch : FaceSearch {
    Vec3 point;
    float best_square;
    int face;
    Vec2 weights;

    __init(Vec3 point, float min_dist)
    {
        this.point = point;
        this.best_square = min_dist * min_dist;
        this.face = -1;
        this.weights = Vec2(0.0);
    }

    float RankNode(Vec3 lower, Vec3 upper)
    {
        return -SquareFurthestDistanceToBox(point, lower, upper);
    }

    bool Reaches(float rank)
    {
        return -rank > best_square;
    }

    [mutating] void Consider(int face, MeshFace corners)
    {
        if (corners.IsSliver())
            return;

        Vec2 weights = corners.FindFurthestWeights(point);
        Vec3 offset = corners.Interpolate(weights.x, weights.y) - point;
        float square = dot(offset, offset);
        if (square <= best_square)
            return;

        this.best_square = square;
        this.face = face;
        this.weights = weights;
    }
}

bool IsNearLine(Vec3 offset, Vec3 edge, float tolerance_square)
{
    float edge_square = dot(edge, edge);
    float along = dot(edge, offset);
    return dot(offset, offset) * edge_square - along * along < tolerance_square * edge_square;
}

float FindFeatureAngle(MeshFace corners, Vec3 closest, float tolerance)
{
    Vec3 ab = corners.b - corners.a;
    Vec3 ac = corners.c - corners.a;
    Vec3 bc = corners.c - corners.b;
    Vec3 from_a = closest - corners.a;
    Vec3 from_b = closest - corners.b;
    Vec3 from_c = closest - corners.c;
    float tolerance_square = tolerance * tolerance;

    if (dot(from_a, from_a) < tolerance_square)
        return acos(dot(normalize(ab), normalize(ac)));
    if (dot(from_b, from_b) < tolerance_square)
        return acos(dot(normalize(bc), normalize(-ab)));
    if (dot(from_c, from_c) < tolerance_square)
        return acos(dot(normalize(-ac), normalize(-bc)));

    bool is_near_edge = IsNearLine(from_a, ab, tolerance_square) ||
                        IsNearLine(from_b, bc, tolerance_square) ||
                        IsNearLine(from_a, ac, tolerance_square);
    return is_near_edge ? float.getPi() : 2.0 * float.getPi();
}

struct NormalSignSearch : FaceSearch {
    Vec3 point;
    float best_distance;
    float tolerance;
    int face;
    Vec2 weights;
    Vec3 closest;
    Vec3 normal_sum;

    __init(Vec3 point, float max_dist, float tolerance)
    {
        this.point = point;
        this.best_distance = max_dist;
        this.tolerance = tolerance;
        this.face = -1;
        this.weights = Vec2(0.0);
        this.closest = Vec3(0.0);
        this.normal_sum = Vec3(0.0);
    }

    float RankNode(Vec3 lower, Vec3 upper)
    {
        return SquareDistanceToBox(point, lower, upper);
    }

    bool Reaches(float rank)
    {
        float reach = best_distance + tolerance;
        return rank < reach * reach;
    }

    [mutating] void Consider(int face, MeshFace corners)
    {
        if (corners.IsSliver())
            return;

        Vec2 weights = corners.FindClosestWeights(point);
        Vec3 closest = corners.Interpolate(weights.x, weights.y);
        float distance = length(closest - point);
        if (distance >= best_distance + tolerance)
            return;

        float angle = FindFeatureAngle(corners, closest, tolerance);
        Vec3 weighted_normal = angle * normalize(corners.FindAreaNormal());
        bool ties_best = distance > best_distance - tolerance;
        normal_sum = ties_best ? normal_sum + weighted_normal : weighted_normal;
        if (distance >= best_distance)
            return;

        this.best_distance = distance;
        this.face = face;
        this.weights = weights;
        this.closest = closest;
    }

    float FindSide()
    {
        return dot(normal_sum, point - closest) > 0.0 ? 1.0 : -1.0;
    }
}

MeshQueryPoint FindClosestFace(MeshData mesh, Vec3 point, float max_dist)
{
    ClosestFaceSearch search = ClosestFaceSearch(point, max_dist);
    SearchFaces(mesh, search);
    return DescribeFacePoint(search.face, search.weights);
}

float FindSideByRays(MeshData mesh, Vec3 point)
{
    int inside_votes = 0;
    for (int axis = 0; axis < 3; ++axis)
    {
        Vec3 direction = Vec3(float(axis == 0), float(axis == 1), float(axis == 2));
        MeshQueryRay hit = FindClosestHit(mesh, point, direction, 0.0, bvh_infinity, -1);
        if (hit.result && hit.sign < 0.0)
            ++inside_votes;
    }
    return inside_votes >= 2 ? -1.0 : 1.0;
}

Vec3 DrawPerturbedDirection(inout RandState state, float perturbation_scale)
{
    static const float shortest_square = 1.0e-8;
    Vec3 direction;
    do
    {
        float x = RandF(state, -perturbation_scale, perturbation_scale);
        float y = RandF(state, -perturbation_scale, perturbation_scale);
        float z = RandF(state, -perturbation_scale, perturbation_scale);
        direction = Vec3(1.0) + Vec3(x, y, z);
    } while (dot(direction, direction) < shortest_square);
    return direction;
}

float FindSideByParity(MeshData mesh, Vec3 point, int n_sample, float perturbation_scale)
{
    static const uint seed = 42u;
    RandState state = RandInit(seed);

    int inside_votes = 0;
    for (int sample = 0; sample < n_sample; ++sample)
    {
        Vec3 direction = DrawPerturbedDirection(state, perturbation_scale);
        bool is_odd = CountCrossings(mesh, point, direction, -1) % 2 != 0;
        if (is_odd)
            ++inside_votes;
    }
    return 2 * inside_votes >= n_sample ? -1.0 : 1.0;
}

extension MeshMoments {
    bool ApproximateSolidAngle(Vec3 point, Vec3 lower, Vec3 upper, float accuracy, out float solid_angle)
    {
        solid_angle = 0.0;
        Vec3 extent = max(center - lower, upper - center);
        Vec3 offset = center - point;
        float distance_square = dot(offset, offset);
        bool is_near = distance_square <= dot(extent, extent) * accuracy * accuracy;
        if (is_near)
            return false;

        float inverse_distance = 1.0 / sqrt(distance_square);
        Vec3 direction = offset * inverse_distance;
        float dipole = dot(normal, direction);
        float first_order = FindFirstOrderTerm(direction);
        float second_order = FindSecondOrderTerm(direction);
        float series = (second_order * inverse_distance + first_order) * inverse_distance + dipole;

        float approximation = series * inverse_distance * inverse_distance;
        if (!isfinite(approximation))
            return false;

        solid_angle = approximation;
        return true;
    }

    float FindFirstOrderTerm(Vec3 direction)
    {
        float trace = first[0][0] + first[1][1] + first[2][2];
        return trace - 3.0 * dot(direction, mul(first, direction));
    }

    float FindSecondOrderTerm(Vec3 direction)
    {
        Vec3 diagonals = second[0][0] + second[1][1] + second[2][2];
        Vec3 traces = Vec3(second[0][0][0] + second[0][1][1] + second[0][2][2],
                           second[1][0][0] + second[1][1][1] + second[1][2][2],
                           second[2][0][0] + second[2][1][1] + second[2][2][2]);
        Vec3 quadratic = Vec3(dot(direction, mul(second[0], direction)),
                              dot(direction, mul(second[1], direction)),
                              dot(direction, mul(second[2], direction)));
        float projected_traces = dot(direction, 2.0 * diagonals + traces);
        return 0.5 * (15.0 * dot(direction, quadratic) - 3.0 * projected_traces);
    }
}

float FindWindingNumber(MeshData mesh, Vec3 point, float accuracy)
{
    static const float inverse_sphere = 1.0 / (4.0 * float.getPi());
    BvhData bvh = mesh.LoadBvh();
    if (bvh.item_count == 0)
        return 0.0;

    float solid_angle = 0.0;
    int stack[bvh_stack_size];
    stack[0] = bvh.root;
    int stack_count = 1;
    while (stack_count > 0)
    {
        int index = stack[--stack_count];
        BvhNode node = bvh.LoadNode(index);
        if (node.IsLeaf())
        {
            for (int position = node.GetFirstItem(); position < node.GetEndItem(); ++position)
                solid_angle += mesh.LoadFace(bvh.primitives[position]).FindSolidAngle(point);
            continue;
        }

        float far_field;
        MeshMoments moments = mesh.moments[index];
        if (moments.ApproximateSolidAngle(point, node.lower, node.upper, accuracy, far_field))
        {
            solid_angle += far_field;
            continue;
        }

        stack[stack_count++] = node.GetLeft();
        stack[stack_count++] = node.GetRight();
    }
    return solid_angle * inverse_sphere;
}

MeshQueryPoint FindFaceSignedByRays(MeshData mesh, Vec3 point, float max_dist)
{
    MeshQueryPoint closest = FindClosestFace(mesh, point, max_dist);
    if (closest.result)
        closest.sign = FindSideByRays(mesh, point);
    return closest;
}

MeshQueryPoint FindFaceSignedByNormal(MeshData mesh, Vec3 point, float max_dist, float epsilon)
{
    float tolerance = mesh.FindAverageEdgeLength() * epsilon;
    NormalSignSearch search = NormalSignSearch(point, max_dist, tolerance);
    SearchFaces(mesh, search);

    MeshQueryPoint closest = DescribeFacePoint(search.face, search.weights);
    if (closest.result)
        closest.sign = search.FindSide();
    return closest;
}

MeshQueryPoint FindFaceSignedByParity(MeshData mesh,
                                      Vec3 point,
                                      float max_dist,
                                      int n_sample,
                                      float perturbation_scale)
{
    MeshQueryPoint closest = FindClosestFace(mesh, point, max_dist);
    if (closest.result)
        closest.sign = FindSideByParity(mesh, point, n_sample, perturbation_scale);
    return closest;
}

MeshQueryPoint FindFaceSignedByWindingNumber(MeshData mesh,
                                             Vec3 point,
                                             float max_dist,
                                             float accuracy,
                                             float threshold)
{
    if (!mesh.HasMoments())
        return FindFaceSignedByRays(mesh, point, max_dist);

    MeshQueryPoint closest = FindClosestFace(mesh, point, max_dist);
    if (closest.result)
        closest.sign = FindWindingNumber(mesh, point, accuracy) > threshold ? -1.0 : 1.0;
    return closest;
}

MeshQueryPoint FindFurthestFace(MeshData mesh, Vec3 point, float min_dist)
{
    FurthestFaceSearch search = FurthestFaceSearch(point, min_dist);
    SearchFaces(mesh, search);
    return DescribeFacePoint(search.face, search.weights);
}

[Differentiable]
MeshQueryPoint MeshQueryPointNoSign(uint64_t id, Vec3 point, no_diff float max_dist)
{
    MeshQueryPoint found = no_diff FindClosestFace(MeshGet(id), point, max_dist);
    return TrackClosestPoint(found, MeshGet(id), point);
}

[Differentiable]
MeshQueryPoint MeshQueryFurthestPointNoSign(uint64_t id, Vec3 point, no_diff float min_dist)
{
    return no_diff FindFurthestFace(MeshGet(id), point, min_dist);
}

[Differentiable]
MeshQueryPoint MeshQueryPointSignNormal(uint64_t id,
                                        Vec3 point,
                                        no_diff float max_dist,
                                        no_diff float epsilon = 1.0e-3)
{
    MeshQueryPoint found = no_diff FindFaceSignedByNormal(MeshGet(id), point, max_dist, epsilon);
    return TrackClosestPoint(found, MeshGet(id), point);
}

[Differentiable]
MeshQueryPoint MeshQueryPointSignParity(uint64_t id,
                                        Vec3 point,
                                        no_diff float max_dist,
                                        int n_sample = 1,
                                        no_diff float perturbation_scale = 0.1)
{
    MeshQueryPoint found =
        no_diff FindFaceSignedByParity(MeshGet(id), point, max_dist, n_sample, perturbation_scale);
    return TrackClosestPoint(found, MeshGet(id), point);
}

[Differentiable]
MeshQueryPoint MeshQueryPointSignWindingNumber(uint64_t id,
                                               Vec3 point,
                                               no_diff float max_dist,
                                               no_diff float accuracy = 2.0,
                                               no_diff float threshold = 0.5)
{
    MeshQueryPoint found =
        no_diff FindFaceSignedByWindingNumber(MeshGet(id), point, max_dist, accuracy, threshold);
    return TrackClosestPoint(found, MeshGet(id), point);
}

}  // namespace chrono_compute
