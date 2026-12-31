// SPDX-License-Identifier: BSD-3-Clause

#include <optional>
#include <utility>
#include <vector>

#include <nanobind/nanobind.h>
#include <nanobind/stl/array.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>
#include <nanobind/stl/vector.h>

#include "bindings.h"
#include "chrono_compute/runtime/device/Device.h"
#include "chrono_compute/runtime/device/Stream.h"
#include "chrono_compute/runtime/graphics/BottomLevelAccelerationStructure.h"
#include "chrono_compute/runtime/graphics/InstanceAccelerationStructure.h"

namespace nb = nanobind;
using namespace nb::literals;

namespace chrono_compute::python {

namespace {

using graphics::AccelerationStructureOptions;
using graphics::BottomLevelAccelerationStructure;
using graphics::BottomLevelOptions;
using graphics::BoxGeometry;
using graphics::BuildPreference;
using graphics::InstanceAccelerationStructure;
using graphics::InstanceFlags;
using graphics::InstanceInputs;
using graphics::TriangleGeometry;

const Device& FindDevice(const TriangleGeometry& geometry)
{
    return geometry.points.GetDevice();
}

const Device& FindDevice(const BoxGeometry& geometry)
{
    return geometry.lowers.GetDevice();
}

template <typename Geometry>
Stream ChooseGeometryStream(
    const std::vector<std::vector<Geometry>>& geometry_lists,
    const std::optional<Stream>& stream
)
{
    for (const std::vector<Geometry>& geometries : geometry_lists)
    {
        if (!geometries.empty())
            return ChooseStream(stream, FindDevice(geometries.front()));
    }
    return ChooseStream(stream, ChooseDevice(std::nullopt, stream));
}

void BindOptions(nb::module_& module)
{
    nb::enum_<BuildPreference>(module, "BuildPreference")
        .value("FAST_TRACE", BuildPreference::FastTrace)
        .value("FAST_BUILD", BuildPreference::FastBuild);

    nb::class_<AccelerationStructureOptions>(module, "AccelerationStructureOptions")
        .def(
            "__init__",
            [](
                AccelerationStructureOptions* options, BuildPreference preference, bool allow_update
            ) { new (options) AccelerationStructureOptions{preference, allow_update}; },
            "preference"_a = BuildPreference::FastTrace,
            "allow_update"_a = false
        )
        .def_rw("preference", &AccelerationStructureOptions::preference)
        .def_rw("allow_update", &AccelerationStructureOptions::allow_update);

    nb::class_<BottomLevelOptions>(module, "BottomLevelOptions")
        .def(
            "__init__",
            [](BottomLevelOptions* options,
               const AccelerationStructureOptions& build,
               bool compact) { new (options) BottomLevelOptions{build, compact}; },
            "build"_a = AccelerationStructureOptions{},
            "compact"_a = false
        )
        .def_rw("build", &BottomLevelOptions::build)
        .def_rw("compact", &BottomLevelOptions::compact);
}

void BindGeometries(nb::module_& module)
{
    nb::class_<TriangleGeometry>(module, "TriangleGeometry")
        .def(
            "__init__",
            [](TriangleGeometry* geometry,
               const Array<Vec3>& points,
               const std::optional<AnyArray>& indices,
               bool is_opaque) { new (geometry) TriangleGeometry{points, indices, is_opaque}; },
            "points"_a,
            "indices"_a = nb::none(),
            "is_opaque"_a = true
        )
        .def_ro("points", &TriangleGeometry::points)
        .def_ro("indices", &TriangleGeometry::indices)
        .def_ro("is_opaque", &TriangleGeometry::is_opaque);

    nb::class_<BoxGeometry>(module, "BoxGeometry")
        .def(
            "__init__",
            [](BoxGeometry* geometry,
               const Array<Vec3>& lowers,
               const Array<Vec3>& uppers,
               bool is_opaque) { new (geometry) BoxGeometry{lowers, uppers, is_opaque}; },
            "lowers"_a,
            "uppers"_a,
            "is_opaque"_a = true
        )
        .def_ro("lowers", &BoxGeometry::lowers)
        .def_ro("uppers", &BoxGeometry::uppers)
        .def_ro("is_opaque", &BoxGeometry::is_opaque);
}

template <typename Geometry>
void BindBottomLevelGeometry(
    nb::module_& module,
    nb::class_<BottomLevelAccelerationStructure>& structure
)
{
    structure
        .def(
            "__init__",
            [](BottomLevelAccelerationStructure* created,
               const std::vector<Geometry>& geometries,
               const BottomLevelOptions& options,
               const std::optional<Stream>& stream) {
                new (created) BottomLevelAccelerationStructure(
                    geometries, options, ChooseGeometryStream<Geometry>({geometries}, stream)
                );
            },
            "geometries"_a,
            "options"_a = BottomLevelOptions{},
            "stream"_a = nb::none()
        )
        .def(
            "rebuild",
            [](const BottomLevelAccelerationStructure& rebuilt,
               const std::vector<Geometry>& geometries,
               const std::optional<Stream>& stream) {
                rebuilt.Rebuild(geometries, ChooseGeometryStream<Geometry>({geometries}, stream));
            },
            "geometries"_a,
            "stream"_a = nb::none()
        )
        .def(
            "refit",
            [](const BottomLevelAccelerationStructure& refitted,
               const std::vector<Geometry>& geometries,
               const std::optional<Stream>& stream) {
                refitted.Refit(geometries, ChooseGeometryStream<Geometry>({geometries}, stream));
            },
            "geometries"_a,
            "stream"_a = nb::none()
        );

    module.def(
        "build_bottom_levels",
        [](const std::vector<std::vector<Geometry>>& geometry_lists,
           const BottomLevelOptions& options,
           const std::optional<Stream>& stream) {
            return graphics::BuildBottomLevels(
                geometry_lists, options, ChooseGeometryStream(geometry_lists, stream)
            );
        },
        "geometry_lists"_a,
        "options"_a = BottomLevelOptions{},
        "stream"_a = nb::none()
    );
    module.def(
        "rebuild_bottom_levels",
        [](const std::vector<BottomLevelAccelerationStructure>& bottom_levels,
           const std::vector<std::vector<Geometry>>& geometry_lists,
           const std::optional<Stream>& stream) {
            graphics::RebuildBottomLevels(
                bottom_levels, geometry_lists, ChooseGeometryStream(geometry_lists, stream)
            );
        },
        "bottom_levels"_a,
        "geometry_lists"_a,
        "stream"_a = nb::none()
    );
    module.def(
        "refit_bottom_levels",
        [](const std::vector<BottomLevelAccelerationStructure>& bottom_levels,
           const std::vector<std::vector<Geometry>>& geometry_lists,
           const std::optional<Stream>& stream) {
            graphics::RefitBottomLevels(
                bottom_levels, geometry_lists, ChooseGeometryStream(geometry_lists, stream)
            );
        },
        "bottom_levels"_a,
        "geometry_lists"_a,
        "stream"_a = nb::none()
    );
}

void BindBottomLevelAccelerationStructure(nb::module_& module)
{
    nb::class_<BottomLevelAccelerationStructure> structure(
        module, "BottomLevelAccelerationStructure"
    );
    BindBottomLevelGeometry<TriangleGeometry>(module, structure);
    BindBottomLevelGeometry<BoxGeometry>(module, structure);
    structure.def_prop_ro("device", &BottomLevelAccelerationStructure::GetDevice)
        .def_prop_ro("id", &BottomLevelAccelerationStructure::GetId)
        .def_prop_ro("memory_size", &BottomLevelAccelerationStructure::GetMemorySize)
        .def(
            "clone",
            [](const BottomLevelAccelerationStructure& source,
               const std::optional<Stream>& stream) {
                return source.Clone(ChooseStream(stream, source.GetDevice()));
            },
            "stream"_a = nb::none()
        );
}

void BindInstanceInputs(nb::module_& module)
{
    nb::enum_<InstanceFlags>(module, "InstanceFlags", nb::is_flag())
        .value("NONE", InstanceFlags::None)
        .value("DISABLE_CULLING", InstanceFlags::DisableCulling)
        .value("FLIP_FACING", InstanceFlags::FlipFacing)
        .value("FORCE_OPAQUE", InstanceFlags::ForceOpaque)
        .value("FORCE_NON_OPAQUE", InstanceFlags::ForceNonOpaque);

    nb::class_<InstanceInputs>(module, "InstanceInputs")
        .def(
            "__init__",
            [](InstanceInputs* inputs,
               const Array<Transform, 2>& poses,
               const Array<int32_t, 2>& bottom_levels,
               const Array<uint8_t, 2>& masks,
               const std::optional<Array<int32_t, 2>>& custom_indices,
               const std::optional<Array<uint8_t, 2>>& flags,
               const std::optional<Array<Vec3, 2>>& scales) {
                new (inputs)
                    InstanceInputs{poses, bottom_levels, masks, custom_indices, flags, scales};
            },
            "poses"_a,
            "bottom_levels"_a,
            "masks"_a,
            "custom_indices"_a = nb::none(),
            "flags"_a = nb::none(),
            "scales"_a = nb::none()
        )
        .def_ro("poses", &InstanceInputs::poses)
        .def_ro("bottom_levels", &InstanceInputs::bottom_levels)
        .def_ro("masks", &InstanceInputs::masks)
        .def_ro("custom_indices", &InstanceInputs::custom_indices)
        .def_ro("flags", &InstanceInputs::flags)
        .def_ro("scales", &InstanceInputs::scales);
}

void BindInstanceAccelerationStructure(nb::module_& module)
{
    nb::class_<InstanceAccelerationStructure>(module, "InstanceAccelerationStructure")
        .def(
            "__init__",
            [](InstanceAccelerationStructure* structure,
               std::vector<BottomLevelAccelerationStructure> bottom_levels,
               const InstanceAccelerationStructure::Shape& shape,
               const AccelerationStructureOptions& options,
               const std::optional<DeviceArgument>& device,
               const std::optional<Stream>& stream) {
                const Stream chosen = ChooseStream(stream, ChooseDevice(device, stream));
                new (structure)
                    InstanceAccelerationStructure(std::move(bottom_levels), shape, options, chosen);
            },
            "bottom_levels"_a,
            "shape"_a,
            "options"_a = AccelerationStructureOptions{},
            "device"_a = nb::none(),
            "stream"_a = nb::none()
        )
        .def_prop_ro(
            "shape",
            [](const InstanceAccelerationStructure& structure) {
                const auto [structure_count, instance_count] = structure.GetShape();
                return std::pair(structure_count, instance_count);
            }
        )
        .def_prop_ro("ids", &InstanceAccelerationStructure::GetIds)
        .def_prop_ro("memory_size", &InstanceAccelerationStructure::GetMemorySize)
        .def("get_id", &InstanceAccelerationStructure::GetId, "structure"_a)
        .def(
            "replace_bottom_level",
            [](InstanceAccelerationStructure& structure,
               int32_t index,
               const BottomLevelAccelerationStructure& bottom_level,
               const std::optional<Stream>& stream) {
                structure.ReplaceBottomLevel(
                    index, bottom_level, ChooseStream(stream, bottom_level.GetDevice())
                );
            },
            "index"_a,
            "bottom_level"_a,
            "stream"_a = nb::none()
        )
        .def(
            "rebuild",
            [](const InstanceAccelerationStructure& structure,
               const InstanceInputs& inputs,
               const std::optional<Stream>& stream) {
                structure.Rebuild(inputs, ChooseStream(stream, inputs.poses.GetDevice()));
            },
            "inputs"_a,
            "stream"_a = nb::none()
        )
        .def(
            "rebuild_structures",
            [](const InstanceAccelerationStructure& structure,
               const InstanceInputs& inputs,
               const std::vector<int32_t>& structures,
               const std::optional<Stream>& stream) {
                structure.RebuildStructures(
                    inputs, structures, ChooseStream(stream, inputs.poses.GetDevice())
                );
            },
            "inputs"_a,
            "structures"_a,
            "stream"_a = nb::none()
        )
        .def(
            "refit",
            [](const InstanceAccelerationStructure& structure,
               const InstanceInputs& inputs,
               const std::optional<Stream>& stream) {
                structure.Refit(inputs, ChooseStream(stream, inputs.poses.GetDevice()));
            },
            "inputs"_a,
            "stream"_a = nb::none()
        )
        .def(
            "refit_structures",
            [](const InstanceAccelerationStructure& structure,
               const InstanceInputs& inputs,
               const std::vector<int32_t>& structures,
               const std::optional<Stream>& stream) {
                structure.RefitStructures(
                    inputs, structures, ChooseStream(stream, inputs.poses.GetDevice())
                );
            },
            "inputs"_a,
            "structures"_a,
            "stream"_a = nb::none()
        )
        .def(
            "refit",
            [](const InstanceAccelerationStructure& structure,
               const Array<Transform, 2>& poses,
               const std::optional<Array<Vec3, 2>>& scales,
               const std::optional<Stream>& stream) {
                const Stream chosen = ChooseStream(stream, poses.GetDevice());
                if (scales)
                    structure.Refit(poses, *scales, chosen);
                else
                    structure.Refit(poses, chosen);
            },
            "poses"_a,
            "scales"_a = nb::none(),
            "stream"_a = nb::none()
        );
}

}  // namespace

void BindGraphics(nb::module_& module)
{
    nb::module_ graphics = module.def_submodule("_graphics");
    BindOptions(graphics);
    BindGeometries(graphics);
    BindBottomLevelAccelerationStructure(graphics);
    BindInstanceInputs(graphics);
    BindInstanceAccelerationStructure(graphics);
}

}  // namespace chrono_compute::python
