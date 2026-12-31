// SPDX-License-Identifier: BSD-3-Clause

#include <cstdint>
#include <optional>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/variant.h>
#include <nanobind/stl/vector.h>

#include "bindings.h"
#include "chrono_compute/python/structures.h"
#include "chrono_compute/spatial/mesh/Mesh.h"

namespace nb = nanobind;
using namespace nb::literals;

namespace chrono_compute::python {

namespace {

struct MeshArguments {
    std::optional<Array<Vec3>> velocities;
    bool support_winding_number;
    bool support_point_ranges;
    BvhConstructorArgument bvh_constructor;
    std::optional<int32_t> bvh_leaf_size;
    std::optional<Array<int32_t>> groups;
    bool support_refit;
    std::optional<int32_t> group_count;
    bool track_growth;
};

Mesh CreateMesh(
    const Array<Vec3>& points,
    const AnyArray& indices,
    const MeshArguments& arguments,
    const std::optional<Stream>& stream
)
{
    MeshOptions options;
    options.velocities = arguments.velocities;
    options.support_winding_number = arguments.support_winding_number;
    options.support_point_ranges = arguments.support_point_ranges;
    options.support_refit = arguments.support_refit;
    options.group_count = arguments.group_count;
    options.track_growth = arguments.track_growth;
    options.bvh_constructor =
        FindBvhConstructor(arguments.bvh_constructor).value_or(options.bvh_constructor);
    options.bvh_leaf_size = arguments.bvh_leaf_size.value_or(options.bvh_leaf_size);
    options.groups = arguments.groups;
    return Mesh(points, indices, ChooseStream(stream, points.GetDevice()), options);
}

}  // namespace

void BindMesh(nb::module_& module)
{
    nb::class_<Mesh>(module, "Mesh")
        .def(
            "__init__",
            [](Mesh* mesh,
               const Array<Vec3>& points,
               const AnyArray& indices,
               const std::optional<Array<Vec3>>& velocities,
               bool support_winding_number,
               bool support_point_ranges,
               const BvhConstructorArgument& bvh_constructor,
               const std::optional<int32_t>& bvh_leaf_size,
               const std::optional<Array<int32_t>>& groups,
               bool support_refit,
               const std::optional<int32_t>& group_count,
               bool track_growth,
               const std::optional<Stream>& stream) {
                new (mesh) Mesh(CreateMesh(
                    points,
                    indices,
                    {velocities,
                     support_winding_number,
                     support_point_ranges,
                     bvh_constructor,
                     bvh_leaf_size,
                     groups,
                     support_refit,
                     group_count,
                     track_growth},
                    stream
                ));
            },
            "points"_a,
            "indices"_a,
            "velocities"_a = nb::none(),
            "support_winding_number"_a = false,
            "support_point_ranges"_a = false,
            "bvh_constructor"_a = nb::none(),
            "bvh_leaf_size"_a = nb::none(),
            "groups"_a = nb::none(),
            "support_refit"_a = true,
            "group_count"_a = nb::none(),
            "track_growth"_a = false,
            "stream"_a = nb::none()
        )
        .def(StructureMembers())
        .def_prop_rw(
            "points",
            &Mesh::GetPoints,
            [](Mesh& mesh, const Array<Vec3>& points) {
                mesh.SetPoints(points, mesh.GetDevice().GetStream());
            }
        )
        .def_prop_rw(
            "velocities",
            &Mesh::GetVelocities,
            [](Mesh& mesh, const Array<Vec3>& velocities) {
                mesh.SetVelocities(velocities, mesh.GetDevice().GetStream());
            }
        )
        .def_prop_ro("indices", [](const Mesh& mesh) -> AnyArray { return mesh.GetIndices(); })
        .def_prop_ro("groups", &Mesh::GetGroups)
        .def_prop_ro("support_winding_number", &Mesh::SupportsWindingNumber)
        .def_prop_ro("support_point_ranges", &Mesh::SupportsPointRanges)
        .def_prop_ro("support_refit", &Mesh::SupportsRefit)
        .def_prop_ro("group_count", &Mesh::GetGroupCount)
        .def_prop_ro("group_roots", &Mesh::GetGroupRoots)
        .def_prop_ro("track_growth", &Mesh::TracksGrowth)
        .def_prop_ro("bvh_constructor", &Mesh::GetBvhConstructor)
        .def_prop_ro("revision", &Mesh::GetRevision)
        .def_prop_ro("topology_revision", &Mesh::GetTopologyRevision)
        .def(
            "refit",
            [](Mesh& mesh, const std::optional<Stream>& stream) {
                mesh.Refit(ChooseStream(stream, mesh.GetDevice()));
            },
            "stream"_a = nb::none()
        )
        .def(
            "rebuild",
            [](Mesh& mesh,
               const BvhConstructorArgument& bvh_constructor,
               const std::optional<Stream>& stream) {
                mesh.Rebuild(
                    ChooseStream(stream, mesh.GetDevice()), FindBvhConstructor(bvh_constructor)
                );
            },
            "bvh_constructor"_a = nb::none(),
            "stream"_a = nb::none()
        )
        .def(
            "set_topology",
            [](Mesh& mesh,
               const Array<Vec3>& points,
               const AnyArray& indices,
               const std::optional<Array<Vec3>>& velocities,
               const std::optional<Array<int32_t>>& groups,
               const BvhConstructorArgument& bvh_constructor,
               const std::optional<int32_t>& group_count,
               const std::optional<Stream>& stream) {
                MeshTopologyOptions options;
                options.velocities = velocities;
                options.groups = groups;
                options.bvh_constructor = FindBvhConstructor(bvh_constructor);
                options.group_count = group_count;
                mesh.SetTopology(points, indices, ChooseStream(stream, mesh.GetDevice()), options);
            },
            "points"_a,
            "indices"_a,
            "velocities"_a = nb::none(),
            "groups"_a = nb::none(),
            "bvh_constructor"_a = nb::none(),
            "group_count"_a = nb::none(),
            "stream"_a = nb::none()
        )
        .def(
            "set_point_range",
            [](Mesh& mesh,
               int32_t first,
               const Array<Vec3>& points,
               const std::optional<Stream>& stream) {
                mesh.SetPointRange(first, points, ChooseStream(stream, mesh.GetDevice()));
            },
            "first"_a,
            "points"_a,
            "stream"_a = nb::none()
        )
        .def(
            "refit_point_range",
            [](Mesh& mesh, int32_t first, int32_t count, const std::optional<Stream>& stream) {
                mesh.RefitPointRange(first, count, ChooseStream(stream, mesh.GetDevice()));
            },
            "first"_a,
            "count"_a,
            "stream"_a = nb::none()
        )
        .def(
            "refit_groups",
            [](Mesh& mesh, const Array<Bool>& mask, const std::optional<Stream>& stream) {
                mesh.RefitGroups(mask, ChooseStream(stream, mesh.GetDevice()));
            },
            "mask"_a,
            "stream"_a = nb::none()
        )
        .def(
            "rebuild_groups",
            [](Mesh& mesh, const Array<Bool>& mask, const std::optional<Stream>& stream) {
                mesh.RebuildGroups(mask, ChooseStream(stream, mesh.GetDevice()));
            },
            "mask"_a,
            "stream"_a = nb::none()
        )
        .def(
            "measure_growth",
            [](const Mesh& mesh, const Array<float>& growth, const std::optional<Stream>& stream) {
                mesh.MeasureGrowth(growth, ChooseStream(stream, mesh.GetDevice()));
            },
            "growth"_a,
            "stream"_a = nb::none()
        );

    module.def(
        "refit_meshes",
        [](const std::vector<Mesh>& meshes, const std::optional<Stream>& stream) {
            if (!meshes.empty())
                RefitMeshes(meshes, ChooseStream(stream, meshes.front().GetDevice()));
        },
        "meshes"_a,
        "stream"_a = nb::none()
    );
}

}  // namespace chrono_compute::python
