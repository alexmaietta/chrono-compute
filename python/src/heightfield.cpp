// SPDX-License-Identifier: BSD-3-Clause

#include <cstdint>
#include <cstring>
#include <optional>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/pair.h>

#include "array/host_values.h"
#include "bindings.h"
#include "chrono_compute/python/structures.h"
#include "chrono_compute/spatial/heightfield/Heightfield.h"

namespace nb = nanobind;
using namespace nb::literals;

namespace chrono_compute::python {

namespace {

HeightfieldRegion ConvertRegion(nb::handle value)
{
    const nb::object element = ToNumpyElement(value, dtype_for<HeightfieldRegion>);
    const nb::bytes bytes = nb::cast<nb::bytes>(element.attr("tobytes")());

    HeightfieldRegion region = {};
    std::memcpy(&region, bytes.c_str(), sizeof(region));
    return region;
}

}  // namespace

void BindHeightfield(nb::module_& module)
{
    nb::enum_<HeightfieldCasting>(module, "HeightfieldCasting")
        .value("MARCH", HeightfieldCasting::March)
        .value("TRIANGLES", HeightfieldCasting::Triangles);
    nb::class_<Heightfield>(module, "Heightfield")
        .def(
            "__init__",
            [](Heightfield* heightfield,
               const Array<float, 3>& heights,
               const std::pair<float, float>& spacing,
               int32_t border,
               HeightfieldCasting hardware_casting,
               const std::optional<Stream>& stream) {
                new (heightfield) Heightfield(
                    heights,
                    {spacing.first, spacing.second},
                    ChooseStream(stream, heights.GetDevice()),
                    {border, hardware_casting}
                );
            },
            "heights"_a,
            "spacing"_a,
            "border"_a = 0,
            "hardware_casting"_a = HeightfieldCasting::March,
            "stream"_a = nb::none()
        )
        .def(StructureMembers())
        .def_prop_rw(
            "heights",
            &Heightfield::GetHeights,
            [](Heightfield& heightfield, const Array<float, 3>& heights) {
                heightfield.SetHeights(heights, heightfield.GetDevice().GetStream());
            }
        )
        .def_prop_ro(
            "spacing",
            [](const Heightfield& heightfield) {
                const Vec2& spacing = heightfield.GetSpacing();
                return std::pair(spacing.x, spacing.y);
            }
        )
        .def_prop_ro("border", &Heightfield::GetBorder)
        .def_prop_ro("hardware_casting", &Heightfield::GetHardwareCasting)
        .def_prop_ro("revision", &Heightfield::GetRevision)
        .def("get_grid_revision", &Heightfield::GetGridRevision, "grid"_a)
        .def(
            "refit",
            [](Heightfield& heightfield,
               const std::optional<Array<int32_t>>& grids,
               const std::optional<Stream>& stream) {
                const Stream chosen = ChooseStream(stream, heightfield.GetDevice());
                if (grids)
                    heightfield.Refit(*grids, chosen);
                else
                    heightfield.Refit(chosen);
            },
            "grids"_a = nb::none(),
            "stream"_a = nb::none()
        )
        .def(
            "set_region",
            [](Heightfield& heightfield,
               nb::handle region,
               const Array<float, 2>& heights,
               const std::optional<Stream>& stream) {
                heightfield.SetRegion(
                    ConvertRegion(region), heights, ChooseStream(stream, heightfield.GetDevice())
                );
            },
            "region"_a,
            "heights"_a,
            "stream"_a = nb::none()
        )
        .def(
            "refit_region",
            [](Heightfield& heightfield, nb::handle region, const std::optional<Stream>& stream) {
                heightfield.RefitRegion(
                    ConvertRegion(region), ChooseStream(stream, heightfield.GetDevice())
                );
            },
            "region"_a,
            "stream"_a = nb::none()
        )
        .def(
            "refit_regions",
            [](Heightfield& heightfield,
               const Array<HeightfieldRegion>& regions,
               int32_t most_rows,
               int32_t most_columns,
               const std::optional<Stream>& stream) {
                heightfield.RefitRegions(
                    regions, most_rows, most_columns, ChooseStream(stream, heightfield.GetDevice())
                );
            },
            "regions"_a,
            "most_rows"_a,
            "most_columns"_a,
            "stream"_a = nb::none()
        );
}

}  // namespace chrono_compute::python
