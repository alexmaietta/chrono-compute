// SPDX-License-Identifier: BSD-3-Clause

#include <cstdint>
#include <optional>

#include <nanobind/nanobind.h>
#include <nanobind/stl/optional.h>
#include <nanobind/stl/variant.h>

#include "bindings.h"
#include "chrono_compute/python/structures.h"
#include "chrono_compute/spatial/hash_grid/HashGrid.h"

namespace nb = nanobind;
using namespace nb::literals;

namespace chrono_compute::python {

void BindHashGrid(nb::module_& module)
{
    nb::class_<HashGrid>(module, "HashGrid")
        .def(
            "__init__",
            [](HashGrid* grid,
               int32_t dim_x,
               int32_t dim_y,
               int32_t dim_z,
               const std::optional<DeviceArgument>& device,
               const std::optional<Stream>& stream) {
                new (grid) HashGrid(
                    {dim_x, dim_y, dim_z}, ChooseStream(stream, ChooseDevice(device, stream))
                );
            },
            "dim_x"_a,
            "dim_y"_a,
            "dim_z"_a,
            "device"_a = nb::none(),
            "stream"_a = nb::none()
        )
        .def(StructureMembers())
        .def_prop_ro("revision", &HashGrid::GetRevision)
        .def(
            "reserve",
            [](HashGrid& grid, int32_t num_points, bool) { grid.Reserve(num_points); },
            "num_points"_a,
            "with_groups"_a = false
        )
        .def(
            "build",
            [](HashGrid& grid,
               const Array<Vec3>& points,
               float radius,
               const std::optional<Array<int32_t>>& groups,
               const ItemCountArgument& point_count,
               const std::optional<Stream>& stream) {
                grid.Build(
                    points,
                    radius,
                    ChooseStream(stream, grid.GetDevice()),
                    groups,
                    ToItemCount(point_count)
                );
            },
            "points"_a,
            "radius"_a,
            "groups"_a = nb::none(),
            "point_count"_a = nb::none(),
            "stream"_a = nb::none()
        );
}

}  // namespace chrono_compute::python
