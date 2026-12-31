// SPDX-License-Identifier: BSD-3-Clause

#include <algorithm>
#include <cctype>
#include <cstdint>
#include <optional>
#include <string>
#include <variant>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/string.h>
#include <nanobind/stl/variant.h>

#include "bindings.h"
#include "chrono_compute/python/structures.h"
#include "chrono_compute/runtime/core/Error.h"

namespace nb = nanobind;
using namespace nb::literals;

namespace chrono_compute::python {

namespace {

BvhConstructor ParseConstructor(std::string name)
{
    std::transform(name.begin(), name.end(), name.begin(), [](unsigned char letter) {
        return static_cast<char>(std::tolower(letter));
    });

    if (name == "sah")
        return BvhConstructor::Sah;
    if (name == "median")
        return BvhConstructor::Median;
    if (name == "lbvh")
        return BvhConstructor::Lbvh;
    throw ArgumentError("Unknown BVH constructor {}, expected sah, median or lbvh", name);
}

struct BvhArguments {
    BvhConstructorArgument constructor;
    std::optional<Array<int32_t>> groups;
    int32_t leaf_size;
    std::optional<int32_t> group_count;
    bool track_growth;
};

Bvh CreateBvh(
    const Array<Vec3>& lowers,
    const Array<Vec3>& uppers,
    const BvhArguments& arguments,
    const std::optional<Stream>& stream
)
{
    BvhOptions options;
    options.constructor = FindBvhConstructor(arguments.constructor).value_or(options.constructor);
    options.leaf_size = arguments.leaf_size;
    options.group_count = arguments.group_count;
    options.track_growth = arguments.track_growth;
    options.groups = arguments.groups;
    return Bvh(lowers, uppers, ChooseStream(stream, lowers.GetDevice()), options);
}

}  // namespace

std::optional<BvhConstructor> FindBvhConstructor(const BvhConstructorArgument& constructor)
{
    if (!constructor)
        return std::nullopt;
    if (const BvhConstructor* chosen = std::get_if<BvhConstructor>(&*constructor))
        return *chosen;
    return ParseConstructor(std::get<std::string>(*constructor));
}

void BindBvh(nb::module_& module)
{
    nb::enum_<BvhConstructor>(module, "BvhConstructor")
        .value("SAH", BvhConstructor::Sah)
        .value("MEDIAN", BvhConstructor::Median)
        .value("LBVH", BvhConstructor::Lbvh);

    nb::class_<Bvh>(module, "Bvh")
        .def(
            "__init__",
            [](Bvh* bvh,
               const Array<Vec3>& lowers,
               const Array<Vec3>& uppers,
               const BvhConstructorArgument& constructor,
               const std::optional<Array<int32_t>>& groups,
               int32_t leaf_size,
               const std::optional<int32_t>& group_count,
               bool track_growth,
               const std::optional<Stream>& stream) {
                new (bvh) Bvh(CreateBvh(
                    lowers,
                    uppers,
                    {constructor, groups, leaf_size, group_count, track_growth},
                    stream
                ));
            },
            "lowers"_a,
            "uppers"_a,
            "constructor"_a = nb::none(),
            "groups"_a = nb::none(),
            "leaf_size"_a = 1,
            "group_count"_a = nb::none(),
            "track_growth"_a = false,
            "stream"_a = nb::none()
        )
        .def(StructureMembers())
        .def_prop_ro("lowers", &Bvh::GetLowers)
        .def_prop_ro("uppers", &Bvh::GetUppers)
        .def_prop_ro("groups", &Bvh::GetGroups)
        .def_prop_ro("group_count", &Bvh::GetGroupCount)
        .def_prop_ro("group_roots", &Bvh::GetGroupRoots)
        .def_prop_ro("track_growth", &Bvh::TracksGrowth)
        .def_prop_ro("constructor", &Bvh::GetConstructor)
        .def_prop_ro("revision", &Bvh::GetRevision)
        .def(
            "refit",
            [](Bvh& bvh, const std::optional<Stream>& stream) {
                bvh.Refit(ChooseStream(stream, bvh.GetDevice()));
            },
            "stream"_a = nb::none()
        )
        .def(
            "rebuild",
            [](Bvh& bvh,
               const BvhConstructorArgument& constructor,
               const std::optional<Stream>& stream) {
                bvh.Rebuild(ChooseStream(stream, bvh.GetDevice()), FindBvhConstructor(constructor));
            },
            "constructor"_a = nb::none(),
            "stream"_a = nb::none()
        )
        .def(
            "refit_groups",
            [](Bvh& bvh, const Array<Bool>& mask, const std::optional<Stream>& stream) {
                bvh.RefitGroups(mask, ChooseStream(stream, bvh.GetDevice()));
            },
            "mask"_a,
            "stream"_a = nb::none()
        )
        .def(
            "rebuild_groups",
            [](Bvh& bvh, const Array<Bool>& mask, const std::optional<Stream>& stream) {
                bvh.RebuildGroups(mask, ChooseStream(stream, bvh.GetDevice()));
            },
            "mask"_a,
            "stream"_a = nb::none()
        )
        .def(
            "measure_growth",
            [](const Bvh& bvh, const Array<float>& growth, const std::optional<Stream>& stream) {
                bvh.MeasureGrowth(growth, ChooseStream(stream, bvh.GetDevice()));
            },
            "growth"_a,
            "stream"_a = nb::none()
        );
}

}  // namespace chrono_compute::python
